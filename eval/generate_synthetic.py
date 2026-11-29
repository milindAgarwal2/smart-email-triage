"""Generate synthetic labeled emails for review (PLAN.md §7.2).

    python eval/generate_synthetic.py plan     [--per-category 10]   # dry run: what + cost
    python eval/generate_synthetic.py generate [--per-category 10]   # calls the API
    python eval/generate_synthetic.py show     [--n 15]              # review candidates
    python eval/generate_synthetic.py merge    [--exclude cand-0003,cand-0017]

`generate` writes data/<tenant>/candidates.jsonl, never the dataset itself.
`merge` adds reviewed candidates to the dataset and removes the candidates file.
Needs ANTHROPIC_API_KEY and GENERATOR_MODEL in .env (generate only).
"""

from __future__ import annotations

import argparse
import random
import sys
import textwrap
from pathlib import Path

from triage.dataset import DatasetError, load_dataset
from triage.providers import AnthropicProvider, ProviderError, load_env, model_from_env
from triage.synth import estimate, generate, merge, plan_specs, write_jsonl
from triage.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    data = Path(args.data)
    return data, data.with_name("candidates.jsonl"), Path(args.taxonomy)


def cmd_plan(args: argparse.Namespace, run: bool) -> int:
    data, candidates_path, taxonomy_path = _paths(args)
    taxonomy = load_taxonomy(taxonomy_path)
    existing = load_dataset(data)
    plan = plan_specs(existing, taxonomy, per_category=args.per_category, seed=args.seed)

    load_env()
    try:
        model = model_from_env("GENERATOR_MODEL")
    except ProviderError as err:
        print(err)
        return 1
    tokens_in, tokens_out, cost = estimate(plan, taxonomy, model)
    print(f"model: {model}")
    print(f"emails to generate: {len(plan.specs)} in {len(plan.jobs)} batches")
    cost_text = "unknown (no price for this model)" if cost is None else f"~${cost:.2f}"
    print(f"estimated tokens: ~{tokens_in:,} in, ~{tokens_out:,} out; estimated cost: {cost_text}")
    if not run:
        print("dry run only; use 'generate' to call the API")
        return 0
    if not plan.specs:
        print("nothing to generate")
        return 0

    result = generate(plan, taxonomy, AnthropicProvider(), model, existing)
    write_jsonl(candidates_path, result.candidates)
    actual = "unknown" if result.cost_usd is None else f"${result.cost_usd:.2f}"
    print(f"kept {len(result.candidates)}, rejected {len(result.rejected)}; actual cost {actual}")
    for reason in result.rejected:
        print("  rejected:", reason)
    print(f"candidates written to {candidates_path}; review with 'show', then 'merge'")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    _, candidates_path, _ = _paths(args)
    candidates = load_dataset(candidates_path)
    sample = random.Random(args.seed).sample(candidates, min(args.n, len(candidates)))
    for e in sample:
        labels = f"{e.gold_category}/{e.gold_subtype} urgency={e.gold_urgency.value}"
        extra = f" +{e.gold_secondary}" if e.gold_secondary else ""
        signals = f" signals={e.gold_signals}" if e.gold_signals else ""
        print(f"=== {e.id}  {labels}{extra}{signals}  tags={e.tags}")
        print(f"Subject: {e.subject}")
        print(textwrap.indent(e.body, "  "))
        print(f"  [note] {e.note}\n")
    print(f"showing {len(sample)} of {len(candidates)} candidates")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    data, candidates_path, _ = _paths(args)
    existing = load_dataset(data)
    candidates = load_dataset(candidates_path)
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
    unknown = exclude - {c.id for c in candidates}
    if unknown:
        print(f"unknown candidate ids in --exclude: {sorted(unknown)}")
        return 1
    merged = merge(candidates, existing, id_prefix=data.parent.name, exclude=exclude)
    write_jsonl(data, merged)
    candidates_path.unlink()
    print(
        f"added {len(merged) - len(existing)} emails ({len(exclude)} excluded); now {len(merged)}"
    )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=["plan", "generate", "show", "merge"])
    parser.add_argument("--data", default=str(ROOT / "data" / "hvac" / "emails_synthetic.jsonl"))
    parser.add_argument("--taxonomy", default=str(ROOT / "taxonomies" / "hvac.yaml"))
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--exclude", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        if args.command in ("plan", "generate"):
            return cmd_plan(args, run=args.command == "generate")
        if args.command == "show":
            return cmd_show(args)
        return cmd_merge(args)
    except (DatasetError, FileNotFoundError) as err:
        print(err)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
