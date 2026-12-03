"""The eval runner (PLAN.md §6 v0.2, §7.3).

    est = estimate_cost(emails, taxonomy, model, few_shot=False)   # no API call
    run = run_eval(emails, taxonomy, provider, model, few_shot=False,
                   results_root=..., summary_path=...)
    run.metrics   # the numbers (also in metrics.json)
    run.out_dir   # eval/results/<timestamp>-<mode>/

`provider=None` runs rules-only (safety rules + keywords, $0).

Rules:
- Only `split: eval` emails are scored; seed emails never are (hard rule #6).
- After MAX_PROVIDER_ERRORS_IN_A_ROW provider errors the run stops and saves
  what it has (e.g. credit ran out), instead of paying for a failing run.
- Eval does not write to the decision log (data/triage.db).
- A `needs_human` answer counts as wrong in `accuracy`; `accuracy_decided`
  and `needs_human_rate` are reported next to it.

Each run writes predictions.jsonl, metrics.json, confusion.csv and report.md
to its own folder, and adds one row to summary.md (the committed overview).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from triage.classifier import MAX_EXAMPLE_CHARS, output_schema, system_prompt, user_prompt
from triage.dataset import DatasetEmail
from triage.metrics import (
    accuracy,
    calibration,
    confusion,
    macro_f1,
    per_label,
    percentile,
    set_prf,
)
from triage.pipeline import run_pipeline
from triage.providers import PRICES_PER_MTOK, Provider
from triage.retrieval import Retriever
from triage.safety import check_email
from triage.sanitize import sanitize
from triage.schemas import DecidedBy, Decision
from triage.taxonomy import Taxonomy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "eval" / "results"
# Tracked result logs that runs append to (ignored by the git-dirty check).
RESULT_LOGS = ("eval/results/summary.md", "eval/results/calibration.md")

MAX_PROVIDER_ERRORS_IN_A_ROW = 5
PROVIDER_ERROR_PREFIX = "provider error"  # how the classifier reports one

# Offline cost estimate (no API call). Output includes adaptive thinking,
# which varies, so we give a range; the high end also allows 10% retries.
CHARS_PER_TOKEN = 4
OUTPUT_TOKENS_LOW = 300
OUTPUT_TOKENS_HIGH = 1_500
RETRY_ALLOWANCE = 1.10


def mode_name(provider: Provider | None, few_shot: bool, retrieval: bool = False) -> str:
    return "rules_only" if provider is None else model_mode(few_shot, retrieval)


def model_mode(few_shot: bool, retrieval: bool = False) -> str:
    """The name of a model run: zero_shot, few_shot, retrieval or few_shot_retrieval."""
    if retrieval:
        return "few_shot_retrieval" if few_shot else "retrieval"
    return "few_shot" if few_shot else "zero_shot"


# Per retrieved example: the fence markers, "Correct labels: {...}" and spacing.
EXAMPLE_OVERHEAD_CHARS = 150
EXAMPLES_INTRO_CHARS = 300


def _examples_chars(emails: list[DatasetEmail], k: int) -> int:
    """Rough size of the examples block: k examples of average seed length (capped)."""
    seeds = [e for e in emails if e.split == "seed"]
    if k <= 0 or not seeds:
        return 0
    avg = sum(min(len(e.subject) + len(e.body) + 1, MAX_EXAMPLE_CHARS) for e in seeds) / len(seeds)
    return EXAMPLES_INTRO_CHARS + min(k, len(seeds)) * int(avg + EXAMPLE_OVERHEAD_CHARS)


# ---------------------------------------------------------------------------
# Which emails
# ---------------------------------------------------------------------------


def pick_emails(emails: list[DatasetEmail], limit: int | None = None) -> list[DatasetEmail]:
    """Eval-split emails only. With a limit, take categories in turn so a small
    trial run still covers every category."""
    pool = [e for e in emails if e.split == "eval"]
    if limit is None or limit >= len(pool):
        return pool
    by_category: dict[str, list[DatasetEmail]] = defaultdict(list)
    for e in pool:  # dicts keep insertion order: categories in file order
        by_category[e.gold_category].append(e)
    picked: list[DatasetEmail] = []
    while len(picked) < limit:
        for queue in by_category.values():
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


def split_halves(emails: list[DatasetEmail]) -> dict[str, str]:
    """Split the eval emails into two fixed halves, "A" and "B" (v0.4 feedback loop).

    Sorted by (category, id), then alternated, so both halves get every category
    in equal measure (within one) and the split never depends on file order.
    """
    pool = sorted((e for e in emails if e.split == "eval"), key=lambda e: (e.gold_category, e.id))
    return {e.id: "AB"[i % 2] for i, e in enumerate(pool)}


# ---------------------------------------------------------------------------
# Cost estimate (dry run)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostEstimate:
    model: str
    n_emails: int
    n_model_calls: int  # emails not decided by a safety rule
    input_tokens: int
    low_usd: float | None  # None: the model's price is unknown
    high_usd: float | None


def estimate_cost(
    emails: list[DatasetEmail],
    taxonomy: Taxonomy,
    model: str,
    *,
    few_shot: bool = False,
    limit: int | None = None,
    retrieval_k: int = 0,
) -> CostEstimate:
    """Estimate a model run's cost from prompt sizes. Never calls a provider.

    `retrieval_k` > 0 adds an estimated examples block to every call (from the
    average seed email length; the real examples are not looked up).
    """
    picked = pick_emails(emails, limit)
    fixed_chars = len(system_prompt(taxonomy, few_shot=few_shot))
    fixed_chars += len(json.dumps(output_schema(taxonomy)))
    fixed_chars += _examples_chars(emails, retrieval_k)
    calls = 0
    chars = 0
    for e in picked:
        email = e.to_email_in(taxonomy.tenant_id)
        if check_email(email, taxonomy.safety_rule_sets):
            continue  # decided by a safety rule: no model call
        calls += 1
        chars += fixed_chars + len(user_prompt(sanitize(email)))
    input_tokens = chars // CHARS_PER_TOKEN

    price = PRICES_PER_MTOK.get(model)
    if price is None:
        low = high = None
    else:
        low = (input_tokens * price[0] + calls * OUTPUT_TOKENS_LOW * price[1]) / 1e6
        high = (input_tokens * price[0] + calls * OUTPUT_TOKENS_HIGH * price[1]) / 1e6
        high *= RETRY_ALLOWANCE
    return CostEstimate(model, len(picked), calls, input_tokens, low, high)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


@dataclass
class EvalRun:
    metrics: dict[str, Any]
    out_dir: Path
    records: list[dict[str, Any]]


def _record(e: DatasetEmail, d: Decision) -> dict[str, Any]:
    return {
        "id": e.id,
        "tags": e.tags,
        "gold_category": e.gold_category,
        "gold_subtype": e.gold_subtype,
        "gold_urgency": e.gold_urgency.value,
        "gold_signals": e.gold_signals,
        "category": d.category,
        "subtype": d.subtype,
        "urgency": d.urgency.value,
        "signals": [s.id for s in d.signals],
        "decided_by": d.decided_by.value,
        "needs_human": d.needs_human,
        "confidence": d.confidence,
        "correct": d.category == e.gold_category,
        "error": d.error,
        "example_ids": d.retrieval.example_ids,  # retrieval mode (v0.4); else []
        "best_similarity": d.retrieval.best_similarity,
        "novel": d.retrieval.novel,
        "cost_usd": d.cost_usd,
        "latency_ms": d.latency_ms,
        "decision": d.model_dump(mode="json"),
    }


def run_eval(
    emails: list[DatasetEmail],
    taxonomy: Taxonomy,
    provider: Provider | None,
    model: str | None,
    *,
    few_shot: bool = False,
    limit: int | None = None,
    results_root: Path = DEFAULT_RESULTS,
    summary_path: Path | None = None,
    now: datetime | None = None,
    retriever: Retriever | None = None,
    retrieval_info: dict[str, Any] | None = None,
    mode_suffix: str = "",
) -> EvalRun:
    now = now or datetime.now().astimezone()
    mode = mode_name(provider, few_shot, retrieval=retriever is not None) + mode_suffix
    picked = pick_emails(emails, limit)

    records: list[dict[str, Any]] = []
    errors_in_a_row = provider_errors = 0
    stopped_early = False
    for e in picked:
        d = run_pipeline(e.to_email_in(taxonomy.tenant_id), taxonomy, provider, model,
                         few_shot=few_shot, retriever=retriever)  # fmt: skip
        if e.id in d.retrieval.example_ids:
            # Hard rule #6: an eval email in the store would show the model its own label.
            raise ValueError(
                f"leak: eval email {e.id} was retrieved as an example; rebuild the store"
            )
        records.append(_record(e, d))
        if d.error and d.error.startswith(PROVIDER_ERROR_PREFIX):
            provider_errors += 1
            errors_in_a_row += 1
            if errors_in_a_row >= MAX_PROVIDER_ERRORS_IN_A_ROW:
                stopped_early = True
                break
        else:
            errors_in_a_row = 0

    metrics = compute_metrics(records, taxonomy)
    metrics.update(
        mode=mode,
        model=model if provider is not None else None,
        n_seed_skipped=sum(e.split == "seed" for e in emails),
        stopped_early=stopped_early,
        provider_errors=provider_errors,
        run=_run_info(taxonomy, provider, few_shot, now),
    )
    if retriever is not None:
        metrics["retrieval"] = _retrieval_stats(records, taxonomy, retrieval_info)

    out_dir = _new_out_dir(results_root, now, mode)
    _write_outputs(out_dir, records, metrics, taxonomy)
    _append_summary(summary_path or results_root / "summary.md", metrics, out_dir)
    return EvalRun(metrics, out_dir, records)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(records: list[dict[str, Any]], taxonomy: Taxonomy) -> dict[str, Any]:
    labels = taxonomy.category_ids
    gold = [r["gold_category"] for r in records]
    pred = [r["category"] for r in records]
    n = len(records)

    decided = [r for r in records if not r["needs_human"]]
    scores = per_label(gold, pred, labels)

    safety_id = taxonomy.safety_category
    safety: dict[str, Any] = {"recall": None, "precision": None, "support": 0, "missed": []}
    if safety_id:
        s = scores[safety_id]
        safety = {
            "recall": s.recall if s.support else None,
            "precision": s.precision,
            "support": s.support,
            "missed": [
                r["id"]
                for r in records
                if r["gold_category"] == safety_id and r["category"] != safety_id
            ],  # fmt: skip
        }

    with_subtype = [r for r in records if r["correct"] and r["gold_subtype"]]
    signal_scores = set_prf(
        [set(r["gold_signals"]) for r in records], [set(r["signals"]) for r in records]
    )

    tag_rows: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        for tag in r["tags"]:
            tag_rows[tag].append(r["correct"])

    costs = [r["cost_usd"] for r in records]
    total_cost = None if any(c is None for c in costs) else sum(costs)
    latencies = [r["latency_ms"] for r in records]

    return {
        "n": n,
        "accuracy": accuracy(gold, pred),
        "accuracy_decided": accuracy(
            [r["gold_category"] for r in decided], [r["category"] for r in decided]
        ),
        "needs_human_rate": len([r for r in records if r["needs_human"]]) / n if n else 0.0,
        "macro_f1": macro_f1(gold, pred, labels),
        "per_category": {k: asdict(v) for k, v in scores.items()},
        "safety": safety,
        "urgency_accuracy": accuracy(
            [r["gold_urgency"] for r in records], [r["urgency"] for r in records]
        ),
        "subtype_accuracy": (
            sum(r["subtype"] == r["gold_subtype"] for r in with_subtype) / len(with_subtype)
            if with_subtype
            else None
        ),
        "signals": asdict(signal_scores),
        "calibration": [
            asdict(b)
            for b in calibration(
                [r["confidence"] for r in records], [r["correct"] for r in records]
            )
        ],  # fmt: skip
        "per_tag": {
            tag: {"n": len(oks), "accuracy": sum(oks) / len(oks)}
            for tag, oks in sorted(tag_rows.items())
        },
        "decided_by": {
            kind.value: sum(r["decided_by"] == kind.value for r in records) for kind in DecidedBy
        },
        "cost": {
            "total_usd": total_cost,
            "per_email_usd": total_cost / n if total_cost is not None and n else total_cost,
        },
        "latency": {"p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95)},
        "confusion": confusion(gold, pred, labels),
    }


# ---------------------------------------------------------------------------
# Run details
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _retrieval_stats(
    records: list[dict[str, Any]], taxonomy: Taxonomy, info: dict[str, Any] | None
) -> dict[str, Any]:
    """How retrieval behaved: how many emails got examples, how many were novel."""
    looked_up = [r for r in records if r["decision"]["retrieval"]["used"]]
    sims = [r["best_similarity"] for r in looked_up if r["best_similarity"] is not None]
    return {
        **(info or {}),
        "k": taxonomy.thresholds.retrieval_k,
        "novelty_min_similarity": taxonomy.thresholds.novelty_min_similarity,
        "n_with_examples": len(looked_up),
        "n_novel": sum(r["novel"] for r in looked_up),
        "n_failed": sum(bool(r["decision"]["retrieval"]["error"]) for r in records),
        "mean_best_similarity": sum(sims) / len(sims) if sims else None,
    }


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _run_info(
    taxonomy: Taxonomy, provider: Provider | None, few_shot: bool, now: datetime
) -> dict[str, Any]:
    # Only changes to tracked files count: new result folders must not mark a run dirty.
    status = _git("status", "--porcelain", "--untracked-files=no")
    if status is not None:
        # Each run appends a row to these tracked logs; that is not a code change.
        status = "\n".join(
            line for line in status.splitlines() if line.split(maxsplit=1)[-1] not in RESULT_LOGS
        )
    prompt_hash = None
    if provider is not None:
        prompt = system_prompt(taxonomy, few_shot=few_shot)
        prompt_hash = _short_hash(prompt + json.dumps(output_schema(taxonomy), sort_keys=True))
    return {
        "date": now.isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "taxonomy_version": taxonomy.version,
        "taxonomy_hash": _short_hash(taxonomy.model_dump_json()),  # catches unversioned edits
        "prompt_hash": prompt_hash,
    }


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def _new_out_dir(root: Path, now: datetime, mode: str) -> Path:
    base = f"{now:%Y%m%d-%H%M%S}-{mode}"
    path, i = root / base, 2
    while path.exists():  # two runs in the same second
        path, i = root / f"{base}-{i}", i + 1
    path.mkdir(parents=True)
    return path


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _usd(x: float | None) -> str:
    return "unknown" if x is None else f"${x:.5f}"


def _write_outputs(
    out_dir: Path, records: list[dict[str, Any]], metrics: dict[str, Any], taxonomy: Taxonomy
) -> None:
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    matrix = metrics["confusion"]
    columns = list(next(iter(matrix.values())).keys()) if matrix else []
    with (out_dir / "confusion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gold \\ predicted", *columns])
        for gold_label, row in matrix.items():
            writer.writerow([gold_label, *row.values()])

    (out_dir / "report.md").write_text(render_report(metrics, columns), encoding="utf-8")


def render_report(m: dict[str, Any], columns: list[str]) -> str:
    safety = m["safety"]
    lines = [f"# Eval: {m['mode']}" + (f" ({m['model']})" if m["model"] else ""), ""]

    # Status first: a safety miss or an early stop must not hide in a table.
    if safety["recall"] is None:
        lines.append("**Safety recall: n/a** (no safety emails in this run)")
    elif safety["recall"] < 1.0:
        lines.append(
            f"**FAIL: safety recall {_pct(safety['recall'])}** "
            f"(missed: {', '.join(safety['missed'])}). Target is 100% (hard rule #1)."
        )
    else:
        lines.append(f"**Safety recall: {_pct(safety['recall'])}, PASS**")
    if m["stopped_early"]:
        lines.append(
            f"\n**STOPPED EARLY** after {MAX_PROVIDER_ERRORS_IN_A_ROW} provider errors in a "
            f"row; only {m['n']} emails were scored."
        )

    lines += [
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Emails scored | {m['n']} (seed skipped: {m['n_seed_skipped']}) |",
        f"| Accuracy (needs_human counts as wrong) | {_pct(m['accuracy'])} |",
        f"| Accuracy on decided emails | {_pct(m['accuracy_decided'])} |",
        f"| needs_human rate | {_pct(m['needs_human_rate'])} |",
        f"| Macro-F1 | {_num(m['macro_f1'])} |",
        f"| Safety recall / precision | {_pct(safety['recall'])} / {_pct(safety['precision'])} |",
        f"| Urgency accuracy | {_pct(m['urgency_accuracy'])} |",
        f"| Subtype accuracy (category right) | {_pct(m['subtype_accuracy'])} |",
        f"| Signal precision / recall | {_pct(m['signals']['precision'])} / "
        f"{_pct(m['signals']['recall'])} |",
        f"| Provider errors | {m['provider_errors']} |",
        f"| Cost total / per email | {_usd(m['cost']['total_usd'])} / "
        f"{_usd(m['cost']['per_email_usd'])} |",
        f"| Latency p50 / p95 | {m['latency']['p50_ms']} / {m['latency']['p95_ms']} ms |",
        f"| Decided by | {', '.join(f'{k}: {v}' for k, v in m['decided_by'].items() if v)} |",
        "",
        "## Per category",
        "",
        "| Category | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cat, s in m["per_category"].items():
        lines.append(
            f"| {cat} | {_num(s['precision'], 2)} | {_num(s['recall'], 2)} | "
            f"{_num(s['f1'], 2)} | {s['support']} |"
        )

    lines += ["", "## Confusion matrix", "", "Rows: gold. Columns: predicted.", ""]
    lines.append("| gold \\ predicted | " + " | ".join(columns) + " |")
    lines.append("|---" * (len(columns) + 1) + "|")
    for gold_label, row in m["confusion"].items():
        cells = [str(v) if v else "." for v in row.values()]
        lines.append(f"| {gold_label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Confidence calibration",
        "",
        "| Confidence | Emails | Accuracy | Mean confidence |",
        "|---|---|---|---|",
    ]
    for b in m["calibration"]:
        lines.append(
            f"| {b['low']:.1f}-{b['high']:.1f} | {b['n']} | {_pct(b['accuracy'])} | "
            f"{_num(b['mean_confidence'], 2)} |"
        )

    lines += ["", "## By tag", "", "| Tag | Emails | Accuracy |", "|---|---|---|"]
    for tag, t in m["per_tag"].items():
        lines.append(f"| {tag} | {t['n']} | {_pct(t['accuracy'])} |")

    run = m["run"]
    lines += [
        "",
        "## Run",
        "",
        f"- Date: {run['date']}",
        f"- Commit: {run['git_commit']}" + (" (uncommitted changes)" if run["git_dirty"] else ""),
        f"- Taxonomy: version {run['taxonomy_version']}, hash {run['taxonomy_hash']}",
        f"- Prompt hash: {run['prompt_hash'] or 'n/a (rules-only)'}",
        "",
    ]
    return "\n".join(lines)


SUMMARY_HEADER = """# Eval results

One row per run of `eval/run_eval.py`. Each run's full report is in its folder
under `eval/results/` (not committed). Accuracy counts needs_human as wrong.

| Date | Mode | Model | N | Accuracy | Macro-F1 | needs_human | Safety recall | Urgency acc | Cost/email | p95 ms | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
"""  # noqa: E501


def _append_summary(path: Path, m: dict[str, Any], out_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(SUMMARY_HEADER, encoding="utf-8")
    run = m["run"]
    mode = m["mode"] + (" (stopped early)" if m["stopped_early"] else "")
    commit = (run["git_commit"] or "?") + ("*" if run["git_dirty"] else "")
    cells = [
        run["date"][:16].replace("T", " "),
        mode,
        m["model"] or "-",
        str(m["n"]),
        _pct(m["accuracy"]),
        _num(m["macro_f1"]),
        _pct(m["needs_human_rate"]),
        _pct(m["safety"]["recall"]),
        _pct(m["urgency_accuracy"]),
        _usd(m["cost"]["per_email_usd"]),
        str(m["latency"]["p95_ms"]),
        commit,
        out_dir.name,
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("| " + " | ".join(cells) + " |\n")


def make_embedder() -> Any:
    """The real embedding model (replaced by a FakeEmbedder in tests)."""
    from triage.retrieval import FastEmbedEmbedder

    return FastEmbedEmbedder()


def build_eval_store(
    emails: list[DatasetEmail],
    taxonomy: Taxonomy,
    path: Path,
    reviewed: Sequence[DatasetEmail] = (),
) -> tuple[Any, dict[str, Any]]:
    """A fresh store with the seed split, built for one eval run.

    Fresh every run, so runs are comparable and nothing added by other runs leaks
    in. `reviewed` simulates the feedback loop: eval emails of the OTHER half,
    stored with their correct labels as if staff had reviewed them. Those emails
    are never scored in the same run (the caller scores only the other half).
    """
    from triage.retrieval import ExampleStore, make_client, seed_store

    embedder = make_embedder()
    store = ExampleStore(taxonomy, embedder, make_client(path))
    n = seed_store(store, emails)
    store.add_many(
        (e.to_email_in(taxonomy.tenant_id), e.id, e.gold_category, e.gold_subtype,
         e.gold_urgency, "human_confirmed", None)
        for e in reviewed
    )  # fmt: skip
    return store, {"embedder": embedder.name, "n_examples": n, "n_reviewed": len(reviewed)}


# ---------------------------------------------------------------------------
# Command line (eval/run_eval.py and `cli.py eval` call this)
# ---------------------------------------------------------------------------


def eval_main(argv: list[str]) -> int:
    from triage.dataset import DatasetError, load_dataset
    from triage.providers import ProviderError, classifier_from_env, model_from_env
    from triage.taxonomy import TaxonomyError, load_taxonomy

    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description="Score the pipeline on the eval split (never the seed split).",
    )
    parser.add_argument("--data", default=str(ROOT / "data" / "hvac" / "emails_synthetic.jsonl"))
    parser.add_argument("--taxonomy", default=str(ROOT / "taxonomies" / "hvac.yaml"))
    parser.add_argument("--rules-only", action="store_true", help="no API key, $0")
    parser.add_argument("--few-shot", action="store_true", help="add taxonomy examples")
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="add similar seed emails as examples (fresh store from the seed split each run)",
    )
    parser.add_argument(
        "--half", choices=["A", "B"], help="score only this fixed half of the eval emails"
    )
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="with --retrieval and --half: also store the OTHER half, with correct labels",
    )
    parser.add_argument("--limit", type=int, help="score only N emails (categories in turn)")
    parser.add_argument("--dry-run", action="store_true", help="estimate cost; no API call")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="results folder")
    args = parser.parse_args(argv)

    try:
        taxonomy = load_taxonomy(args.taxonomy)
        emails = load_dataset(args.data)
    except (TaxonomyError, DatasetError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.feedback and not (args.retrieval and args.half):
        print("error: --feedback needs --retrieval and --half", file=sys.stderr)
        return 2
    reviewed: list[DatasetEmail] = []
    suffix = ""
    if args.half:
        halves = split_halves(emails)
        other = "B" if args.half == "A" else "A"
        if args.feedback:
            reviewed = [e for e in emails if halves.get(e.id) == other]
        # Seeds stay (for the store); only the chosen half of the eval emails is scored.
        emails = [e for e in emails if e.split == "seed" or halves.get(e.id) == args.half]
        suffix = ("_feedback" if args.feedback else "") + f"_half_{args.half.lower()}"
    if args.rules_only and args.retrieval:
        print(
            "error: --retrieval needs a model; it cannot be used with --rules-only", file=sys.stderr
        )
        return 2
    if args.rules_only and args.dry_run:
        print("rules-only costs $0; nothing to estimate")
        return 0

    try:
        if args.dry_run:
            model = model_from_env("CLASSIFIER_MODEL")
            k = taxonomy.thresholds.retrieval_k if args.retrieval else 0
            est = estimate_cost(
                emails, taxonomy, model, few_shot=args.few_shot, limit=args.limit, retrieval_k=k
            )
            mode = model_mode(args.few_shot, args.retrieval) + suffix
            print(
                f"{model}, {mode}: {est.n_emails} emails, {est.n_model_calls} model calls "
                f"(the rest are decided by safety rules), about {est.input_tokens:,} input "
                f"tokens\nestimated cost: {_usd(est.low_usd)} to {_usd(est.high_usd)}"
            )
            return 0
        provider: Provider | None = None
        model_id: str | None = None
        if not args.rules_only:
            provider, model_id = classifier_from_env()
    except ProviderError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="triage-eval-chroma-") as chroma_dir:
        retriever, info = None, None
        if args.retrieval:
            retriever, info = build_eval_store(emails, taxonomy, Path(chroma_dir), reviewed)
            print(
                f"retrieval: {info['n_examples']} seed + {info['n_reviewed']} reviewed examples, "
                f"embedder {info['embedder']}"
            )
        run = run_eval(emails, taxonomy, provider, model_id, few_shot=args.few_shot,
                       limit=args.limit, results_root=Path(args.results),
                       retriever=retriever, retrieval_info=info,
                       mode_suffix=suffix)  # fmt: skip
    m = run.metrics
    print(render_report(m, list(next(iter(m["confusion"].values())).keys())).split("\n## ")[0])
    print(
        f"accuracy {_pct(m['accuracy'])}, macro-F1 {_num(m['macro_f1'])}, needs_human "
        f"{_pct(m['needs_human_rate'])}, cost {_usd(m['cost']['total_usd'])}\n"
        f"report: {run.out_dir / 'report.md'}"
    )
    return 1 if m["stopped_early"] else 0
