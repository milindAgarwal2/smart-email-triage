"""Judge calibration (PLAN.md §6 v0.3, F-07, F-08, D47).

    est = estimate_calibration_cost(emails, taxonomy, cls_model, judge_model)  # no API call
    run = run_calibration(emails, taxonomy, provider, cls_model, judge_model)
    run.metrics   # the numbers (also in metrics.json)
    run.out_dir   # eval/results/<timestamp>-calibration/

The idea: judge **every** email that reaches the model once, whatever the
trigger rules say, and save one record per email. Every metric, including what
any confidence threshold would do, is then computed from those records with
no further API calls (`compute_calibration(load_records(path), taxonomy)`).

A record says what the classifier answered (after the code rules), what the
judge answered, the verdict, and the cost and time of each. "Classifier wrong"
means its category or its final urgency is wrong, because that is what the
judge compares (D45). A judge failure (verdict None) counts as a flag, since in
the pipeline it sends the email to a person (hard rule #4).

Only `split: eval` emails are used (hard rule #6). Calibration does not write
to the decision log. Each run writes predictions.jsonl, metrics.json and
report.md to its own folder and adds one row to eval/results/calibration.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from triage.classifier import classify, user_prompt
from triage.dataset import DatasetEmail
from triage.evaluation import (
    CHARS_PER_TOKEN,
    DEFAULT_RESULTS,
    MAX_PROVIDER_ERRORS_IN_A_ROW,
    OUTPUT_TOKENS_HIGH,
    OUTPUT_TOKENS_LOW,
    PROVIDER_ERROR_PREFIX,
    RETRY_ALLOWANCE,
    ROOT,
    _new_out_dir,
    _num,
    _pct,
    _run_info,
    _usd,
    estimate_cost,
    pick_emails,
)
from triage.judge import critique_schema, critique_system_prompt, judge
from triage.metrics import percentile
from triage.providers import PRICES_PER_MTOK, Provider
from triage.rules import apply_rules
from triage.safety import check_email
from triage.sanitize import sanitize
from triage.schemas import Urgency
from triage.taxonomy import Risk, Taxonomy

# The confidence thresholds tried offline (the taxonomy's current one must be here).
THRESHOLDS = (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)

# Confidence buckets [low, high); the last one also holds 1.0.
BUCKETS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0))

# Cost estimate: share of judged emails expected to need the critique call,
# and the size of the two answers the critique prompt shows.
CRITIQUE_SHARE = 0.2
CRITIQUE_ANSWERS_CHARS = 1_600

SUMMARY_NAME = "calibration.md"


# ---------------------------------------------------------------------------
# Running (paid: one classifier call and one or two judge calls per email)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationRun:
    metrics: dict[str, Any]
    out_dir: Path
    records: list[dict[str, Any]]


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _record(e: DatasetEmail, kind: str, **fields: Any) -> dict[str, Any]:
    """One email's record. Fields not given are empty (e.g. no judge)."""
    data: dict[str, Any] = {
        "id": e.id,
        "gold_category": e.gold_category,
        "gold_urgency": e.gold_urgency.value,
        "tags": e.tags,
        "kind": kind,
        "category": None,
        "urgency": None,
        "confidence": None,
        "high_risk": False,
        "injection": False,
        "category_ok": False,
        "urgency_ok": False,
        "verdict": None,
        "blind_category": None,
        "blind_urgency": None,
        "judge_category": None,
        "judge_urgency": None,
        "error_type": None,
        "critiqued": False,
        "evidence_found": None,
        "classifier_cost_usd": 0.0,
        "judge_cost_usd": 0.0,
        "classifier_ms": 0,
        "judge_ms": 0,
        "error": None,
    }
    data.update(fields)
    if data["category"] is not None:
        data["category_ok"] = data["category"] == e.gold_category
        data["urgency_ok"] = data["urgency"] == e.gold_urgency.value
    return data


def calibrate_one(
    e: DatasetEmail, taxonomy: Taxonomy, provider: Provider, cls_model: str, judge_model: str
) -> dict[str, Any]:
    """Classify one email and judge the answer, whatever the trigger rules say."""
    email = e.to_email_in(taxonomy.tenant_id)

    # 1. Safety rules in code first, as in the pipeline (hard rule #1): never judged.
    start = time.perf_counter()
    if check_email(email, taxonomy.safety_rule_sets):
        return _record(e, "safety_rule", category=taxonomy.safety_category,
                       urgency=Urgency.CRITICAL.value, classifier_ms=_ms(start))  # fmt: skip

    # 2. Classifier, then the code rules (urgency floor, critical only for safety).
    res = classify(email, taxonomy, provider, cls_model)
    cls_ms = _ms(start)
    if res.output is None:
        return _record(e, "classifier_failed", classifier_cost_usd=res.cost_usd,
                       classifier_ms=cls_ms, error=res.error)  # fmt: skip
    out = res.output
    clean = sanitize(email)
    rules = apply_rules(out, taxonomy, f"{clean.subject}\n{clean.body}")
    category = taxonomy.get(out.category)

    # 3. The judge, on every answer (the trigger rules are applied offline).
    start = time.perf_counter()
    jr = judge(email, taxonomy, out, provider, judge_model)
    final = jr.output
    return _record(
        e,
        "classifier",
        category=out.category,
        urgency=rules.urgency.value,
        confidence=out.confidence,
        high_risk=category is not None and category.risk == Risk.HIGH,
        injection=out.injection_suspected,  # the same signal the pipeline triggers on
        verdict=jr.verdict.value if jr.verdict else None,
        blind_category=jr.blind.category if jr.blind else None,
        blind_urgency=jr.blind_urgency.value if jr.blind_urgency else None,
        judge_category=final.judge_category if final else None,
        judge_urgency=final.judge_urgency.value if final and final.judge_urgency else None,
        error_type=final.error_type.value if final and final.error_type else None,
        critiqued=jr.critiqued,
        evidence_found=jr.evidence_found,
        classifier_cost_usd=res.cost_usd,
        judge_cost_usd=jr.cost_usd,
        classifier_ms=cls_ms,
        judge_ms=_ms(start),
        error=jr.error,
    )


def run_calibration(
    emails: list[DatasetEmail],
    taxonomy: Taxonomy,
    provider: Provider,
    cls_model: str,
    judge_model: str,
    *,
    limit: int | None = None,
    results_root: Path = DEFAULT_RESULTS,
    summary_path: Path | None = None,
    now: datetime | None = None,
) -> CalibrationRun:
    now = now or datetime.now().astimezone()
    picked = pick_emails(emails, limit)  # eval split only (hard rule #6)

    records: list[dict[str, Any]] = []
    errors_in_a_row = provider_errors = 0
    stopped_early = False
    for e in picked:
        r = calibrate_one(e, taxonomy, provider, cls_model, judge_model)
        records.append(r)
        if PROVIDER_ERROR_PREFIX in (r["error"] or ""):
            provider_errors += 1
            errors_in_a_row += 1
            if errors_in_a_row >= MAX_PROVIDER_ERRORS_IN_A_ROW:
                stopped_early = True  # e.g. credit ran out: stop paying for failures
                break
        else:
            errors_in_a_row = 0

    metrics = compute_calibration(records, taxonomy)
    run = _run_info(taxonomy, provider, False, now)
    run.update(classifier_model=cls_model, judge_model=judge_model)
    metrics.update(
        mode="calibration",
        n_seed_skipped=sum(e.split == "seed" for e in emails),
        stopped_early=stopped_early,
        provider_errors=provider_errors,
        run=run,
    )

    out_dir = _new_out_dir(results_root, now, "calibration")
    _write_outputs(out_dir, records, metrics)
    _append_summary(summary_path or results_root / SUMMARY_NAME, metrics, out_dir)
    return CalibrationRun(metrics, out_dir, records)


def load_records(path: Path) -> list[dict[str, Any]]:
    """A saved run's records (predictions.jsonl), to recompute metrics for $0."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Metrics (pure functions over records; no provider)
# ---------------------------------------------------------------------------


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _wrong(r: dict[str, Any]) -> bool:
    return not (r["category_ok"] and r["urgency_ok"])


def _flagged(r: dict[str, Any]) -> bool:
    """Disagree, unsure or a failed judge: the pipeline would ask a person."""
    return r["verdict"] != "agree"


def _judged(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["kind"] == "classifier"]


def _sum_cost(records: list[dict[str, Any]], key: str) -> float | None:
    """None if any cost is unknown (an unpriced model), never a too-low total."""
    values = [r[key] for r in records]
    return None if any(v is None for v in values) else sum(values)


def _accuracy(records: list[dict[str, Any]], answer: str, gold: str) -> float | None:
    """How often `answer` matches `gold`, over records where an answer was given."""
    answered = [r for r in records if r[answer] is not None]
    return _rate(sum(r[answer] == r[gold] for r in answered), len(answered))


def judge_stats(records: list[dict[str, Any]], safety_category: str | None) -> dict[str, Any]:
    """The judge on every email it saw (as if it always ran)."""
    judged = _judged(records)
    flagged = [r for r in judged if _flagged(r)]
    wrong = [r for r in judged if _wrong(r)]
    category_wrong = [r for r in judged if not r["category_ok"]]
    urgency_wrong = [r for r in judged if not r["urgency_ok"]]
    return {
        "n": len(judged),
        "flagged": len(flagged),
        "flagged_rate": _rate(len(flagged), len(judged)),
        "failed": sum(r["verdict"] is None for r in judged),
        "critiqued": sum(r["critiqued"] for r in judged),
        "evidence_not_found": sum(r["evidence_found"] is False for r in judged),
        "classifier_wrong": len(wrong),
        # P(classifier wrong | judge flags it)
        "disagreement_precision": _rate(sum(_wrong(r) for r in flagged), len(flagged)),
        # P(judge flags it | classifier wrong)
        "error_catch_rate": _rate(sum(_flagged(r) for r in wrong), len(wrong)),
        "catch_rate_category": _rate(sum(_flagged(r) for r in category_wrong), len(category_wrong)),
        "catch_rate_urgency": _rate(sum(_flagged(r) for r in urgency_wrong), len(urgency_wrong)),
        "blind_category_accuracy": _accuracy(judged, "blind_category", "gold_category"),
        "blind_urgency_accuracy": _accuracy(judged, "blind_urgency", "gold_urgency"),
        "final_category_accuracy": _accuracy(judged, "judge_category", "gold_category"),
        "final_urgency_accuracy": _accuracy(judged, "judge_urgency", "gold_urgency"),
        "missed_safety": [
            r["id"]
            for r in judged
            if r["gold_category"] == safety_category and not r["category_ok"] and not _flagged(r)
        ],
    }


def _triggered(r: dict[str, Any], threshold: float) -> bool:
    """Would the pipeline's trigger rules (judge_triggers) send this answer to the judge?"""
    return r["kind"] == "classifier" and (
        r["high_risk"] or r["injection"] or r["confidence"] < threshold
    )


def threshold_sweep(
    records: list[dict[str, Any]],
    thresholds: tuple[float, ...] = THRESHOLDS,
    safety_category: str | None = "safety_hazard",
) -> list[dict[str, Any]]:
    """What each `judge_below_confidence` value would do, from the saved records."""
    n = len(records)
    judged = _judged(records)
    errors = [r for r in judged if _wrong(r)]
    failed = sum(r["kind"] == "classifier_failed" for r in records)
    rows = []
    for t in thresholds:
        triggered = [r for r in judged if _triggered(r, t)]
        flagged = [r for r in triggered if _flagged(r)]
        caught = sum(_triggered(r, t) and _flagged(r) for r in errors)
        cost = _sum_cost(triggered, "judge_cost_usd")
        latencies = [
            r["classifier_ms"] + (r["judge_ms"] if _triggered(r, t) else 0) for r in records
        ]
        rows.append(
            {
                "threshold": t,
                "judged": len(triggered),
                "judged_rate": _rate(len(triggered), n),
                # a flag from the judge, or a classifier that gave no valid answer
                "needs_human": len(flagged) + failed,
                "needs_human_rate": _rate(len(flagged) + failed, n),
                "errors": len(errors),
                "caught": caught,
                "missed": len(errors) - caught,
                "precision": _rate(sum(_wrong(r) for r in flagged), len(flagged)),
                "missed_safety": [
                    r["id"]
                    for r in judged
                    if r["gold_category"] == safety_category
                    and not r["category_ok"]
                    and not (_triggered(r, t) and _flagged(r))
                ],
                "judge_cost_per_email": cost / n if cost is not None and n else cost,
                "p95_ms": percentile(latencies, 95),
            }
        )
    return rows


def reliability(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The classifier's accuracy per confidence bucket (is its confidence honest?)."""
    scored = [r for r in records if r["kind"] == "classifier" and r["confidence"] is not None]
    rows = []
    for i, (low, high) in enumerate(BUCKETS):
        last = i == len(BUCKETS) - 1
        inside = [
            r for r in scored if low <= r["confidence"] < high or (last and r["confidence"] == high)
        ]
        rows.append(
            {
                "bucket": f"{low:.1f}-{high:.1f}",
                "low": low,
                "high": high,
                "n": len(inside),
                "mean_confidence": (
                    sum(r["confidence"] for r in inside) / len(inside) if inside else None
                ),
                "category_accuracy": _rate(sum(r["category_ok"] for r in inside), len(inside)),
                "both_accuracy": _rate(sum(not _wrong(r) for r in inside), len(inside)),
            }
        )
    return rows


def compute_calibration(records: list[dict[str, Any]], taxonomy: Taxonomy) -> dict[str, Any]:
    n = len(records)
    judged = _judged(records)
    classifier_usd = _sum_cost(records, "classifier_cost_usd")
    judge_usd = _sum_cost(records, "judge_cost_usd")
    return {
        "n": n,
        "kinds": {
            k: sum(r["kind"] == k for r in records)
            for k in ("safety_rule", "classifier", "classifier_failed")
        },
        "current_threshold": taxonomy.thresholds.judge_below_confidence,
        "classifier": {
            "category_accuracy": _rate(sum(r["category_ok"] for r in judged), len(judged)),
            "urgency_accuracy": _rate(sum(r["urgency_ok"] for r in judged), len(judged)),
            "both_accuracy": _rate(sum(not _wrong(r) for r in judged), len(judged)),
        },
        "judge": judge_stats(records, taxonomy.safety_category),
        "sweep": threshold_sweep(records, THRESHOLDS, taxonomy.safety_category),
        "reliability": reliability(records),
        "cost": {
            "classifier_usd": classifier_usd,
            "judge_usd": judge_usd,
            "judge_per_email": judge_usd / n if judge_usd is not None and n else judge_usd,
        },
        "latency": {
            "p95_ms_classifier": percentile([r["classifier_ms"] for r in records], 95),
            "p95_ms_judge": percentile([r["judge_ms"] for r in judged], 95),
            "p95_ms_with_judge": percentile(
                [r["classifier_ms"] + r["judge_ms"] for r in records], 95
            ),
        },
    }


# ---------------------------------------------------------------------------
# Cost estimate (dry run; never calls a provider)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationEstimate:
    n_emails: int
    n_model_calls: int  # emails not decided by a safety rule: one classifier + one blind call
    critique_calls: int  # expected, from critique_share
    classifier_low_usd: float | None
    classifier_high_usd: float | None
    judge_low_usd: float | None  # blind + critique
    judge_high_usd: float | None
    total_low_usd: float | None
    total_high_usd: float | None


def _add(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def estimate_calibration_cost(
    emails: list[DatasetEmail],
    taxonomy: Taxonomy,
    cls_model: str,
    judge_model: str,
    *,
    critique_share: float = CRITIQUE_SHARE,
    limit: int | None = None,
) -> CalibrationEstimate:
    picked = pick_emails(emails, limit)
    cls = estimate_cost(picked, taxonomy, cls_model)
    blind = estimate_cost(picked, taxonomy, judge_model)  # the same prompt (D45)

    # Critique: its own system prompt and schema, the email, and both answers.
    fixed = len(critique_system_prompt(taxonomy)) + len(json.dumps(critique_schema(taxonomy)))
    sizes = [
        fixed + len(user_prompt(sanitize(email))) + CRITIQUE_ANSWERS_CHARS
        for email in (e.to_email_in(taxonomy.tenant_id) for e in picked)
        if not check_email(email, taxonomy.safety_rule_sets)
    ]
    critiques = math.ceil(len(sizes) * critique_share)
    mean_tokens = sum(sizes) / len(sizes) / CHARS_PER_TOKEN if sizes else 0
    price = PRICES_PER_MTOK.get(judge_model)
    if price is None:
        critique_low = critique_high = None
    else:
        input_usd = critiques * mean_tokens * price[0]
        critique_low = (input_usd + critiques * OUTPUT_TOKENS_LOW * price[1]) / 1e6
        critique_high = (input_usd + critiques * OUTPUT_TOKENS_HIGH * price[1]) / 1e6
        critique_high *= RETRY_ALLOWANCE

    judge_low = _add(blind.low_usd, critique_low)
    judge_high = _add(blind.high_usd, critique_high)
    return CalibrationEstimate(
        n_emails=len(picked),
        n_model_calls=cls.n_model_calls,
        critique_calls=critiques,
        classifier_low_usd=cls.low_usd,
        classifier_high_usd=cls.high_usd,
        judge_low_usd=judge_low,
        judge_high_usd=judge_high,
        total_low_usd=_add(cls.low_usd, judge_low),
        total_high_usd=_add(cls.high_usd, judge_high),
    )


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def _write_outputs(out_dir: Path, records: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(metrics), encoding="utf-8")


def render_report(m: dict[str, Any]) -> str:
    j, cur = m["judge"], m["current_threshold"]
    run = m.get("run", {})
    title = "# Judge calibration"
    if run:
        title += f" ({run['classifier_model']} judged by {run['judge_model']})"
    lines = [title, ""]

    # Status first: a missed safety email or an early stop must not hide in a table.
    if j["missed_safety"]:
        lines.append(f"**FAIL: judge agreed with a missed safety email:** {j['missed_safety']}")
    if m.get("stopped_early"):
        lines.append("**Stopped early** after repeated provider errors; numbers are partial.")
    kinds = m["kinds"]
    lines += [
        f"{m['n']} eval emails: {kinds['classifier']} judged, {kinds['safety_rule']} decided "
        f"by safety rules, {kinds['classifier_failed']} classifier failures.",
        "",
        "## The judge on every email it saw",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Classifier right (category / urgency / both) | "
        f"{_pct(m['classifier']['category_accuracy'])} / "
        f"{_pct(m['classifier']['urgency_accuracy'])} / {_pct(m['classifier']['both_accuracy'])} |",
        f"| Judge flags (disagree, unsure, failed) | {j['flagged']} of {j['n']} "
        f"({_pct(j['flagged_rate'])}); {j['failed']} failed, {j['critiqued']} critiques |",
        f"| **Disagreement precision** P(wrong \\| flag) | {_pct(j['disagreement_precision'])} |",
        f"| **Error catch rate** P(flag \\| wrong) | {_pct(j['error_catch_rate'])} "
        f"({j['classifier_wrong']} errors) |",
        f"| Catch rate: category / urgency errors | {_pct(j['catch_rate_category'])} / "
        f"{_pct(j['catch_rate_urgency'])} |",
        f"| Judge blind answer right (category / urgency) | "
        f"{_pct(j['blind_category_accuracy'])} / {_pct(j['blind_urgency_accuracy'])} |",
        f"| Judge final answer right (category / urgency) | "
        f"{_pct(j['final_category_accuracy'])} / {_pct(j['final_urgency_accuracy'])} |",
        f"| Critique quotes not found in the email | {j['evidence_not_found']} |",
        "",
        f"## Thresholds (`judge_below_confidence`; current {cur})",
        "",
        "High-risk categories and suspected injection are always judged. needs_human "
        "includes classifier failures.",
        "",
        "| Threshold | Judged | needs_human | Errors caught | Missed | Precision "
        "| Missed safety | Judge $/email | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in m["sweep"]:
        mark = " (current)" if row["threshold"] == cur else ""
        lines.append(
            f"| {row['threshold']}{mark} | {row['judged']} ({_pct(row['judged_rate'])}) "
            f"| {row['needs_human']} ({_pct(row['needs_human_rate'])}) "
            f"| {row['caught']} of {row['errors']} | {row['missed']} | {_pct(row['precision'])} "
            f"| {len(row['missed_safety'])} | {_usd(row['judge_cost_per_email'])} "
            f"| {row['p95_ms']} |"
        )
    lines += [
        "",
        "## Classifier accuracy by confidence",
        "",
        "| Confidence | N | Mean | Category right | Category + urgency right |",
        "|---|---|---|---|---|",
    ]
    for row in m["reliability"]:
        lines.append(
            f"| {row['bucket']} | {row['n']} | {_num(row['mean_confidence'], 2)} "
            f"| {_pct(row['category_accuracy'])} | {_pct(row['both_accuracy'])} |"
        )
    c, lat = m["cost"], m["latency"]
    lines += [
        "",
        "## Cost and latency (judging every email)",
        "",
        f"- Classifier: {_usd(c['classifier_usd'])} in total; judge: {_usd(c['judge_usd'])} "
        f"in total, {_usd(c['judge_per_email'])} per email",
        f"- p95 ms: classifier {lat['p95_ms_classifier']}, judge {lat['p95_ms_judge']}, "
        f"both {lat['p95_ms_with_judge']}",
    ]
    if run:
        lines += [
            "",
            "## Run",
            "",
            f"- Date {run['date']}, commit {run['git_commit']}"
            + (" (uncommitted changes)" if run["git_dirty"] else ""),
            f"- Taxonomy {run['taxonomy_version']} ({run['taxonomy_hash']}), "
            f"prompt {run['prompt_hash']}",
        ]
    return "\n".join(lines) + "\n"


SUMMARY_HEADER = """# Judge calibration runs

One row per run of `eval/calibrate_judge.py` (the judge on every email that
reaches the model). Full report in each run's folder under `eval/results/`.
"At current" = with the taxonomy's `judge_below_confidence` at the time.

| Date | Classifier | Judge | N | Judged | Precision | Catch rate | needs_human at current | Missed safety at current | Judge $/email at current | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""  # noqa: E501


def _append_summary(path: Path, m: dict[str, Any], out_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(SUMMARY_HEADER, encoding="utf-8")
    run, j = m["run"], m["judge"]
    current = next((r for r in m["sweep"] if r["threshold"] == m["current_threshold"]), None)
    commit = (run["git_commit"] or "?") + ("*" if run["git_dirty"] else "")
    cells = [
        run["date"][:16].replace("T", " "),
        run["classifier_model"],
        run["judge_model"] + (" (stopped early)" if m["stopped_early"] else ""),
        str(m["n"]),
        str(j["n"]),
        _pct(j["disagreement_precision"]),
        _pct(j["error_catch_rate"]),
        _pct(current["needs_human_rate"]) if current else "n/a",
        str(len(current["missed_safety"])) if current else "n/a",
        _usd(current["judge_cost_per_email"]) if current else "n/a",
        commit,
        out_dir.name,
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("| " + " | ".join(cells) + " |\n")


# ---------------------------------------------------------------------------
# Command line (eval/calibrate_judge.py calls this)
# ---------------------------------------------------------------------------


def calibrate_main(argv: list[str]) -> int:
    from triage.dataset import DatasetError, load_dataset
    from triage.providers import ProviderError, classifier_from_env, model_from_env
    from triage.taxonomy import TaxonomyError, load_taxonomy

    parser = argparse.ArgumentParser(
        prog="calibrate_judge.py",
        description="Judge every eval email once and measure the judge (never the seed split).",
    )
    parser.add_argument("--data", default=str(ROOT / "data" / "hvac" / "emails_synthetic.jsonl"))
    parser.add_argument("--taxonomy", default=str(ROOT / "taxonomies" / "hvac.yaml"))
    parser.add_argument("--limit", type=int, help="only N emails (categories in turn)")
    parser.add_argument("--dry-run", action="store_true", help="estimate cost; no API call")
    parser.add_argument("--from-records", help="recompute from a saved predictions.jsonl ($0)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="results folder")
    args = parser.parse_args(argv)

    try:
        taxonomy = load_taxonomy(args.taxonomy)
        if args.from_records:
            records = load_records(Path(args.from_records))
            print(render_report(compute_calibration(records, taxonomy)), end="")
            return 0
        emails = load_dataset(args.data)
    except (TaxonomyError, DatasetError, FileNotFoundError, json.JSONDecodeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    try:
        if args.dry_run:
            cls_model = model_from_env("CLASSIFIER_MODEL")
            judge_model = model_from_env("JUDGE_MODEL")
            est = estimate_calibration_cost(
                emails, taxonomy, cls_model, judge_model, limit=args.limit
            )
            print(
                f"{est.n_emails} emails, {est.n_model_calls} reach the model (the rest are "
                f"decided by safety rules), about {est.critique_calls} critiques\n"
                f"classifier {cls_model}: {_usd(est.classifier_low_usd)} to "
                f"{_usd(est.classifier_high_usd)}\n"
                f"judge {judge_model}: {_usd(est.judge_low_usd)} to {_usd(est.judge_high_usd)}\n"
                f"estimated total: {_usd(est.total_low_usd)} to {_usd(est.total_high_usd)}"
            )
            return 0
        provider, cls_model = classifier_from_env()
        judge_model = model_from_env("JUDGE_MODEL")
    except ProviderError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    run = run_calibration(emails, taxonomy, provider, cls_model, judge_model, limit=args.limit,
                          results_root=Path(args.results))  # fmt: skip
    print(render_report(run.metrics).split("\n## Thresholds")[0])
    print(f"report: {run.out_dir / 'report.md'}")
    return 1 if run.metrics["stopped_early"] else 0
