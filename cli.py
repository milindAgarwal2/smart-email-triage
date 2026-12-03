"""Command line for smart-email-triage (PLAN.md §6 v0.2).

    python cli.py classify email.json                  # EmailIn JSON
    python cli.py eval --rules-only                    # same as eval/run_eval.py
    python cli.py gen-data plan                        # same as eval/generate_synthetic.py
    python cli.py classify msg.eml --tenant hvac_demo  # raw email file
    python cli.py seed data/hvac/emails_synthetic.jsonl --tenant hvac_demo  # example store
    cat email.json | python cli.py classify -          # JSON from stdin

Options for classify:
    --rules-only     no API key, $0: safety rules + keywords (F-20)
    --few-shot       add the taxonomy's examples to the prompt
    --judge          second opinion from JUDGE_MODEL on risky / unsure emails (F-07)
    --retrieval      add similar past emails as examples (run `seed` first; F-13)
    --tenant ID      tenant for .eml files; fills a missing tenant_id in JSON
                     (never overrides one that is there)
    --db PATH        decision log (default: $TRIAGE_DB or data/triage.db)
    --no-save        do not log the decision

The Decision is printed to stdout as JSON; a one-line summary goes to stderr.
Exit codes: 0 = a decision was made (needs_human included), 2 = bad input or
setup (message on stderr, no traceback).

Claude or rules-only is always an explicit choice: without --rules-only, a
missing ANTHROPIC_API_KEY or CLASSIFIER_MODEL is an error, never a silent
switch to rules-only.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from email import message_from_bytes, policy
from email.utils import parseaddr
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from triage.evaluation import eval_main
from triage.generation import gen_main
from triage.pipeline import run_pipeline
from triage.providers import (
    Provider,
    ProviderError,
    classifier_from_env,
    load_env,
    model_from_env,
)
from triage.registry import UnknownTenantError, load_registry
from triage.schemas import Decision, EmailIn
from triage.store import DecisionStore, default_db_path
from triage.taxonomy import Taxonomy, TaxonomyError

EXIT_OK = 0
EXIT_INPUT = 2


class InputError(Exception):
    """Bad input or setup: printed as one line, exit code 2."""


# ---------------------------------------------------------------------------
# Reading an email
# ---------------------------------------------------------------------------


def _html_to_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def parse_eml(raw: bytes, tenant_id: str | None) -> EmailIn:
    """Turn a raw email (.eml) into an EmailIn. The tenant must be given."""
    if not tenant_id:
        raise InputError(".eml files do not say which business they are for; pass --tenant")
    msg = message_from_bytes(raw, policy=policy.default)

    part = msg.get_body(preferencelist=("plain", "html"))  # type: ignore[attr-defined]
    body = ""
    if part is not None:
        body = part.get_content()
        if part.get_content_type() == "text/html":
            body = _html_to_text(body)

    message_id = (msg.get("Message-ID") or "").strip().strip("<>")
    if not message_id:
        # Same file -> same id, so re-running it can be recognised later.
        message_id = "eml-" + hashlib.sha256(raw).hexdigest()[:16]

    sender = parseaddr(msg.get("From") or "")[1]
    return _validate(
        {
            "tenant_id": tenant_id,
            "message_id": message_id,
            "from": sender,
            "subject": msg.get("Subject") or "",
            "body": body,
        },
        source="email",
    )


def parse_json(text: str, tenant_id: str | None, source: str) -> EmailIn:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        raise InputError(f"invalid email in {source}: not valid JSON ({err})") from None
    if not isinstance(data, dict):
        raise InputError(f"invalid email in {source}: expected a JSON object")
    if tenant_id:
        inside = data.get("tenant_id")
        if inside and inside != tenant_id:
            raise InputError(
                f"--tenant {tenant_id} does not match tenant_id '{inside}' in {source}"
            )
        data["tenant_id"] = inside or tenant_id
    return _validate(data, source)


def _validate(data: dict[str, Any], source: str) -> EmailIn:
    try:
        return EmailIn.model_validate(data)
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'email'}: {e['msg']}" for e in err.errors()
        )
        raise InputError(f"invalid email in {source}: {problems}") from None


def read_email(path_arg: str, tenant_id: str | None) -> EmailIn:
    if path_arg == "-":
        return parse_json(sys.stdin.read(), tenant_id, "stdin")
    path = Path(path_arg)
    if not path.is_file():
        raise InputError(f"{path}: not found")
    if path.suffix.lower() == ".eml":
        return parse_eml(path.read_bytes(), tenant_id)
    return parse_json(path.read_text(encoding="utf-8"), tenant_id, str(path))


# ---------------------------------------------------------------------------
# Provider (replaced by a FakeProvider in tests)
# ---------------------------------------------------------------------------


def make_provider() -> tuple[Provider, str]:
    """Claude, with the model id from CLASSIFIER_MODEL (never from code)."""
    try:
        return classifier_from_env()
    except ProviderError as err:
        raise InputError(str(err)) from None


def judge_model() -> str:
    """The judge's model id, from JUDGE_MODEL."""
    try:
        return model_from_env("JUDGE_MODEL")
    except ProviderError as err:
        raise InputError(str(err)) from None


def make_embedder() -> Any:
    """The real embedding model (replaced by a FakeEmbedder in tests)."""
    from triage.retrieval import FastEmbedEmbedder

    return FastEmbedEmbedder()


def open_store(taxonomy: Taxonomy) -> Any:
    """The tenant's example store at $TRIAGE_CHROMA (default data/chroma)."""
    from triage.retrieval import ExampleStore, default_chroma_path, make_client

    return ExampleStore(taxonomy, make_embedder(), make_client(default_chroma_path()))


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------


def summary(d: Decision) -> str:
    line = (
        f"{d.category} / {d.urgency.value} -> {d.route.assign_to} "
        f"({d.route.sla_minutes} min) [{d.decided_by.value}]"
    )
    if d.judge.ran:
        line += f" judge: {d.judge.verdict.value if d.judge.verdict else 'failed'}"
    if d.needs_human and d.candidates:
        line += f" candidates: {', '.join(d.candidates)}"
    if d.error:
        line += f" ({d.error})"
    if d.cost_usd:
        line += f" ${d.cost_usd:.5f}"
    return line


def cmd_classify(args: argparse.Namespace) -> int:
    email = read_email(args.email, args.tenant)

    try:
        taxonomy = load_registry().get(email.tenant_id)
    except (UnknownTenantError, TaxonomyError) as err:
        raise InputError(str(err).strip("'\"")) from None

    if args.rules_only and args.judge:
        raise InputError("--judge needs a model; it cannot be used with --rules-only")
    if args.rules_only and args.retrieval:
        raise InputError("--retrieval needs a model; it cannot be used with --rules-only")
    retriever = None
    if args.retrieval:
        retriever = open_store(taxonomy)
        if retriever.count() == 0:
            raise InputError(
                f"no examples stored for tenant '{taxonomy.tenant_id}'; run first: "
                f"python cli.py seed <dataset.jsonl> --tenant {taxonomy.tenant_id}"
            )
    if args.rules_only:
        provider: Provider | None = None
        model: str | None = None
    else:
        provider, model = make_provider()
    judge = judge_model() if args.judge else None

    decision = run_pipeline(
        email,
        taxonomy,
        provider,
        model,
        few_shot=args.few_shot,
        judge_model=judge,
        retriever=retriever,
    )

    print(decision.model_dump_json(indent=2))
    print(summary(decision), file=sys.stderr)

    if not args.no_save:
        db = Path(args.db) if args.db else default_db_path()
        if not DecisionStore(db).save(decision):
            print(f"warning: decision not saved to {db} (see log)", file=sys.stderr)
    return EXIT_OK


# ---------------------------------------------------------------------------
# seed: load a dataset's seed emails into the tenant's example store
# ---------------------------------------------------------------------------


def cmd_seed(args: argparse.Namespace) -> int:
    from triage.dataset import DatasetError, load_dataset
    from triage.retrieval import seed_store

    try:
        taxonomy = load_registry().get(args.tenant)
    except (UnknownTenantError, TaxonomyError) as err:
        raise InputError(str(err).strip("'\"")) from None
    try:
        emails = load_dataset(args.data)
    except (DatasetError, FileNotFoundError) as err:
        raise InputError(str(err)) from None

    store = open_store(taxonomy)
    n = seed_store(store, emails)  # seed split only (hard rule #6)
    print(
        f"stored {n} seed emails in {store.collection_name} ({store.count()} examples now); "
        "eval emails are never added",
        file=sys.stderr,
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    classify = commands.add_parser("classify", help="triage one email")
    classify.add_argument("email", help="path to .json or .eml, or - for JSON on stdin")
    classify.add_argument("--tenant", help="tenant id (required for .eml)")
    classify.add_argument("--rules-only", action="store_true", help="no API key: rules + keywords")
    classify.add_argument("--few-shot", action="store_true", help="add taxonomy examples")
    classify.add_argument("--judge", action="store_true", help="second opinion (JUDGE_MODEL)")
    classify.add_argument(
        "--retrieval", action="store_true", help="similar past emails as examples (run seed first)"
    )
    classify.add_argument("--db", help="decision log path (default: $TRIAGE_DB)")
    classify.add_argument("--no-save", action="store_true", help="do not log the decision")
    classify.set_defaults(func=cmd_classify)

    seed = commands.add_parser("seed", help="store a dataset's seed emails as examples")
    seed.add_argument("data", help="dataset .jsonl (only split=seed rows are stored)")
    seed.add_argument("--tenant", required=True, help="tenant id")
    seed.set_defaults(func=cmd_seed)

    # Listed for --help only: main() hands `eval ...` and `gen-data ...` on unparsed.
    commands.add_parser("eval", help="score on the eval split (options: eval/run_eval.py --help)")
    commands.add_parser(
        "gen-data",
        help="synthetic emails: plan / generate / show / merge (options: gen-data --help)",
    )
    return parser


def main(argv: list[str]) -> int:
    if argv[:1] == ["eval"]:
        return eval_main(argv[1:])  # all options belong to eval/run_eval.py
    if argv[:1] == ["gen-data"]:
        return gen_main(argv[1:])  # all options belong to eval/generate_synthetic.py
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except InputError as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_INPUT


if __name__ == "__main__":
    load_env()  # .env only for real runs, never in tests
    sys.exit(main(sys.argv[1:]))
