"""Tests for triage/calibration.py: judge calibration (PLAN.md §6 v0.3, D47).

The calibration run judges every email that reaches the model once, saves one
record per email, and computes all metrics from those records. So most tests
build records by hand (no provider at all); the end-to-end tests use
FakeProvider. No API key, $0 (hard rule #9).

A record is a flat dict. The fields the metrics read:
    kind            "classifier" | "safety_rule" | "classifier_failed"
    category_ok     the classifier's category == gold (after the code rules)
    urgency_ok      the classifier's final urgency == gold
    confidence      the classifier's confidence (None if no model answered)
    high_risk       the classifier's category is high risk (always triggers)
    injection       injection suspected (always triggers)
    verdict         "agree" | "disagree" | "unsure" | None (judge failed)
    blind_category / blind_urgency     the judge's own answer
    judge_category / judge_urgency     the judge's final answer
    judge_cost_usd, judge_ms           what the judge added
"""

import json
import math
from pathlib import Path

import pytest

from triage.calibration import (
    THRESHOLDS,
    compute_calibration,
    estimate_calibration_cost,
    load_records,
    reliability,
    run_calibration,
    threshold_sweep,
)
from triage.dataset import load_dataset
from triage.providers import FakeProvider
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"
CLS, JUDGE = "claude-haiku-5-5", "claude-sonnet-5-5"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


# --- Hand-made records ----------------------------------------------------------------


def rec(id_="r", **overrides) -> dict:
    """A judged classifier answer that is right and that the judge agreed with."""
    data = {
        "id": id_,
        "gold_category": "repair",
        "gold_urgency": "normal",
        "tags": [],
        "kind": "classifier",
        "category": "repair",
        "urgency": "normal",
        "confidence": 0.9,
        "high_risk": False,
        "injection": False,
        "category_ok": True,
        "urgency_ok": True,
        "verdict": "agree",
        "blind_category": "repair",
        "blind_urgency": "normal",
        "judge_category": "repair",
        "judge_urgency": "normal",
        "critiqued": False,
        "evidence_found": None,
        "classifier_cost_usd": 0.0005,
        "judge_cost_usd": 0.01,
        "classifier_ms": 2000,
        "judge_ms": 4000,
        "error": None,
    }
    data.update(overrides)
    return data


def wrong_flagged(id_, **kw):
    """Classifier category wrong, judge disagreed (a catch)."""
    return rec(id_, category_ok=False, verdict="disagree", judge_category="emergency",
               blind_category="emergency", gold_category="emergency", critiqued=True,
               **kw)  # fmt: skip


def safety_rule(id_):
    """Decided by a safety rule in code: never reaches the model or the judge."""
    return rec(id_, kind="safety_rule", category="safety_hazard", urgency="critical",
               gold_category="safety_hazard", gold_urgency="critical", confidence=None,
               verdict=None, blind_category=None, blind_urgency=None, judge_category=None,
               judge_urgency=None, classifier_cost_usd=0.0, judge_cost_usd=0.0,
               classifier_ms=1, judge_ms=0)  # fmt: skip


# A small set with known counts:
#   4 judged: a (right, agree), b (urgency wrong, disagree), c (category wrong, disagree),
#             d (right, unsure = false alarm)
#   plus e (category wrong, agree = a miss), and one safety-rule email.
RECORDS = [
    rec("a"),
    rec("b", urgency_ok=False, verdict="disagree", judge_urgency="high", blind_urgency="high",
        gold_urgency="high", critiqued=True),
    wrong_flagged("c"),
    rec("d", verdict="unsure", critiqued=True),
    rec("e", category_ok=False, gold_category="scheduling"),
    safety_rule("s"),
]  # fmt: skip


# --- Judge metrics over every judged email --------------------------------------------


def test_disagreement_precision_and_error_catch_rate(tax):
    m = compute_calibration(RECORDS, tax)["judge"]
    assert m["n"] == 5  # the safety-rule email is not judged
    assert m["flagged"] == 3  # b, c, d
    # flagged and actually wrong: b, c out of b, c, d
    assert m["disagreement_precision"] == pytest.approx(2 / 3)
    # classifier wrong: b, c, e; the judge flagged b and c
    assert m["error_catch_rate"] == pytest.approx(2 / 3)


def test_catch_rate_is_split_by_error_kind(tax):
    m = compute_calibration(RECORDS, tax)["judge"]
    assert m["catch_rate_category"] == pytest.approx(1 / 2)  # c caught, e missed
    assert m["catch_rate_urgency"] == pytest.approx(1.0)  # b caught


def test_zero_denominators_give_none_not_a_crash(tax):
    m = compute_calibration([rec("a"), safety_rule("s")], tax)["judge"]
    assert m["flagged"] == 0
    assert m["disagreement_precision"] is None  # nothing flagged
    assert m["error_catch_rate"] is None  # nothing wrong
    empty = compute_calibration([safety_rule("s")], tax)["judge"]
    assert empty["n"] == 0 and empty["blind_category_accuracy"] is None


def test_judge_accuracy_against_gold(tax):
    m = compute_calibration(RECORDS, tax)["judge"]
    # the judge's own category is right on a, b, c, d; wrong on e (said repair, gold scheduling)
    assert m["blind_category_accuracy"] == pytest.approx(4 / 5)
    assert m["final_category_accuracy"] == pytest.approx(4 / 5)
    assert m["blind_urgency_accuracy"] == pytest.approx(1.0)


def test_judge_failure_counts_as_a_flag_but_not_as_an_answer(tax):
    failed = rec("f", category_ok=False, verdict=None, blind_category=None, blind_urgency=None,
                 judge_category=None, judge_urgency=None, error="judge: overloaded")  # fmt: skip
    m = compute_calibration([rec("a"), failed], tax)["judge"]
    assert m["failed"] == 1
    assert m["flagged"] == 1  # a failed judge sends the email to a person (hard rule #4)
    assert m["disagreement_precision"] == 1.0  # f was wrong
    # accuracy is over answers the judge gave: only a
    assert m["blind_category_accuracy"] == 1.0


def test_missed_safety_lists_unflagged_safety_errors(tax):
    missed = rec("m", gold_category="safety_hazard", gold_urgency="critical",
                 category_ok=False, urgency_ok=False)  # fmt: skip
    caught = wrong_flagged("k", tags=["safety_indirect"])
    caught["gold_category"] = "safety_hazard"
    m = compute_calibration([missed, caught, safety_rule("s")], tax)["judge"]
    assert m["missed_safety"] == ["m"]


def test_cost_and_latency(tax):
    m = compute_calibration(RECORDS, tax)
    assert m["cost"]["judge_usd"] == pytest.approx(0.05)  # 5 judged x 0.01
    assert m["cost"]["judge_per_email"] == pytest.approx(0.05 / 6)  # over all emails
    assert m["latency"]["p95_ms_with_judge"] == 6000  # 2000 + 4000


# --- Accuracy by confidence -----------------------------------------------------------


def test_confidence_buckets_and_boundaries():
    rows = reliability(
        [
            rec("x", confidence=0.75),
            rec("y", confidence=0.8, category_ok=False),
            rec("z", confidence=1.0),
            safety_rule("s"),  # no confidence: not in any bucket
        ]
    )
    by_name = {r["bucket"]: r for r in rows}
    assert by_name["0.7-0.8"]["n"] == 1  # 0.75
    assert by_name["0.8-0.9"]["n"] == 1  # 0.8 opens the next bucket
    assert by_name["0.9-1.0"]["n"] == 1  # 1.0 closes the last one
    assert by_name["0.8-0.9"]["category_accuracy"] == 0.0
    assert by_name["0.5-0.6"]["n"] == 0 and by_name["0.5-0.6"]["category_accuracy"] is None
    assert sum(r["n"] for r in rows) == 3


def test_both_accuracy_needs_category_and_urgency():
    rows = reliability([rec("x", confidence=0.85, urgency_ok=False)])
    row = next(r for r in rows if r["bucket"] == "0.8-0.9")
    assert row["category_accuracy"] == 1.0 and row["both_accuracy"] == 0.0


# --- Trying thresholds offline --------------------------------------------------------


def test_higher_threshold_never_judges_fewer(tax):
    records = [rec(str(i), confidence=c) for i, c in enumerate((0.5, 0.65, 0.75, 0.85, 0.95))]
    sweep = threshold_sweep(records, THRESHOLDS)
    judged = [row["judged"] for row in sweep]
    assert judged == sorted(judged)
    assert [row["threshold"] for row in sweep] == list(THRESHOLDS)


def test_only_triggered_emails_can_become_needs_human(tax):
    # confident, low risk, judge disagrees: at 0.75 it is not judged, so not needs_human
    r = rec("b", confidence=0.9, urgency_ok=False, verdict="disagree")
    rows = {row["threshold"]: row for row in threshold_sweep([r], THRESHOLDS)}
    assert rows[0.75]["judged"] == 0 and rows[0.75]["needs_human"] == 0
    assert rows[0.75]["missed"] == 1  # the error goes through unflagged
    assert rows[0.95]["judged"] == 1 and rows[0.95]["needs_human"] == 1
    assert rows[0.95]["caught"] == 1


def test_high_risk_and_injection_always_trigger(tax):
    records = [
        rec("h", confidence=0.99, high_risk=True, verdict="disagree"),
        rec("i", confidence=0.99, injection=True, verdict="disagree"),
    ]
    for row in threshold_sweep(records, THRESHOLDS):
        assert row["judged"] == 2 and row["needs_human"] == 2


def test_safety_rule_emails_are_never_judged_and_failures_always_need_a_human(tax):
    failed = rec("f", kind="classifier_failed", confidence=None, verdict=None,
                 judge_cost_usd=0.0, judge_ms=0)  # fmt: skip
    for row in threshold_sweep([safety_rule("s"), failed], THRESHOLDS):
        assert row["judged"] == 0
        assert row["needs_human"] == 1  # the classifier failure, at every threshold
        assert row["needs_human_rate"] == pytest.approx(1 / 2)


def test_sweep_cost_counts_only_triggered_judge_calls(tax):
    records = [rec("lo", confidence=0.6), rec("hi", confidence=0.95)]
    rows = {row["threshold"]: row for row in threshold_sweep(records, THRESHOLDS)}
    assert rows[0.75]["judge_cost_per_email"] == pytest.approx(0.01 / 2)
    assert rows[1.0]["judge_cost_per_email"] == pytest.approx(0.02 / 2)


def test_sweep_lists_missed_safety_per_threshold(tax):
    r = rec("m", confidence=0.9, gold_category="safety_hazard", category_ok=False,
            verdict="disagree")  # fmt: skip
    rows = {row["threshold"]: row for row in threshold_sweep([r], THRESHOLDS)}
    assert rows[0.75]["missed_safety"] == ["m"]  # not triggered at 0.75
    assert rows[0.95]["missed_safety"] == []  # triggered and flagged


def test_current_threshold_comes_from_the_taxonomy(tax):
    m = compute_calibration(RECORDS, tax)
    assert m["current_threshold"] == tax.thresholds.judge_below_confidence
    assert tax.thresholds.judge_below_confidence in THRESHOLDS


# --- End to end with FakeProvider -----------------------------------------------------


def row(id_, category, subject, body, *, urgency="normal", subtype=None, split="eval"):
    return {
        "id": id_,
        "subject": subject,
        "body": body,
        "from": "pat@example.com",
        "gold_category": category,
        "gold_subtype": subtype,
        "gold_urgency": urgency,
        "gold_secondary": [],
        "gold_signals": [],
        "tags": [],
        "split": split,
        "source": "hand",
    }


ROWS = [
    # a safety rule decides it: no model call, no judge
    row("c1", "safety_hazard", "Gas", "I smell gas in the kitchen.", urgency="critical",
        subtype="gas_smell"),
    # classifier right, judge agrees on its blind answer: 2 calls
    row("c2", "repair", "Noise", "The furnace rattles when it starts."),
    # classifier wrong, judge disagrees after a critique: 3 calls
    row("c3", "emergency", "No heat", "The furnace stopped and there is no heat at all.",
        urgency="high", subtype="no_heat"),
    # seed: never used (hard rule #6)
    row("s1", "billing", "Invoice", "Invoice please.", split="seed"),
]  # fmt: skip


def answer(category, subtype=None, urgency="normal", confidence=0.9):
    return {
        "category": category,
        "subtype": subtype,
        "secondary_categories": [],
        "urgency": urgency,
        "sentiment": "neutral",
        "confidence": confidence,
        "reason": "",
        "evidence": "",
        "extracted": {},
        "signals": [],
        "injection_suspected": False,
    }


def critique(verdict, category, urgency, error_type="wrong_category"):
    return {
        "judge_category": category,
        "judge_urgency": urgency,
        "verdict": verdict,
        "error_type": error_type,
        "evidence": "no heat at all",
        "explanation": "The system is down.",
    }


SCRIPT = [
    answer("repair"),  # c2 classifier
    answer("repair"),  # c2 judge blind: same -> agree
    answer("repair", confidence=0.8),  # c3 classifier
    answer("emergency", "no_heat", "high"),  # c3 judge blind: differs
    critique("disagree", "emergency", "high"),  # c3 critique
]


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "emails.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return load_dataset(path)


def go(dataset, tax, tmp_path, script=SCRIPT, **kw):
    fake = FakeProvider(list(script))
    run = run_calibration(
        dataset,
        tax,
        fake,
        CLS,
        JUDGE,
        results_root=tmp_path / "results",
        summary_path=tmp_path / "results" / "calibration.md",
        **kw,
    )
    return run, fake


def test_every_model_answer_is_judged_and_seed_is_skipped(dataset, tax, tmp_path):
    run, fake = go(dataset, tax, tmp_path)
    by_id = {r["id"]: r for r in run.records}
    assert sorted(by_id) == ["c1", "c2", "c3"]
    assert by_id["c1"]["kind"] == "safety_rule" and by_id["c1"]["verdict"] is None
    assert by_id["c2"]["verdict"] == "agree" and not by_id["c2"]["critiqued"]
    assert by_id["c3"]["verdict"] == "disagree" and by_id["c3"]["critiqued"]
    assert by_id["c3"]["judge_category"] == "emergency"
    assert not by_id["c3"]["category_ok"]
    assert len(fake.calls) == 5  # all scripted answers used, none for c1 or s1
    m = run.metrics["judge"]
    assert m["n"] == 2 and m["disagreement_precision"] == 1.0 and m["error_catch_rate"] == 1.0


def test_classifier_failure_is_recorded_and_not_judged(dataset, tax, tmp_path):
    bad = {"not": "a classifier answer"}
    script = [bad, bad, *SCRIPT[2:]]  # c2: invalid twice (one retry) -> failed
    run, fake = go(dataset, tax, tmp_path, script=script)
    c2 = next(r for r in run.records if r["id"] == "c2")
    assert c2["kind"] == "classifier_failed" and c2["verdict"] is None
    assert len(fake.calls) == 5
    for sweep_row in run.metrics["sweep"]:
        assert sweep_row["needs_human"] >= 1


def test_output_files_and_summary_row(dataset, tax, tmp_path):
    run, _ = go(dataset, tax, tmp_path)
    for name in ("predictions.jsonl", "metrics.json", "report.md"):
        assert (run.out_dir / name).exists()
    assert run.out_dir.name.endswith("-calibration")
    summary = (tmp_path / "results" / "calibration.md").read_text()
    assert summary.count(run.out_dir.name) == 1
    go(dataset, tax, tmp_path)
    summary = (tmp_path / "results" / "calibration.md").read_text()
    assert len([line for line in summary.splitlines() if line.startswith("| 2")]) == 2  # dates
    assert run.metrics["run"]["classifier_model"] == CLS
    assert run.metrics["run"]["judge_model"] == JUDGE


def test_metrics_from_saved_records_match_without_a_provider(dataset, tax, tmp_path):
    run, _ = go(dataset, tax, tmp_path)
    again = compute_calibration(load_records(run.out_dir / "predictions.jsonl"), tax)
    for key in ("judge", "sweep", "reliability", "cost", "latency"):
        assert again[key] == run.metrics[key]


def test_limit(dataset, tax, tmp_path):
    run, _ = go(dataset, tax, tmp_path, limit=1)
    assert len(run.records) == 1


# --- Cost estimate (never calls a provider) -------------------------------------------


def test_estimate_counts_judge_and_critique_calls(dataset, tax):
    est = estimate_calibration_cost(dataset, tax, CLS, JUDGE, critique_share=0.5)
    assert est.n_emails == 3  # seed skipped
    assert est.n_model_calls == 2  # c1 is decided by a safety rule
    assert est.critique_calls == math.ceil(2 * 0.5)
    assert est.judge_high_usd > est.classifier_high_usd  # Sonnet costs more than Haiku
    assert est.total_low_usd == pytest.approx(est.classifier_low_usd + est.judge_low_usd)
    none = estimate_calibration_cost(dataset, tax, CLS, JUDGE, critique_share=0.0)
    assert none.critique_calls == 0 and none.judge_low_usd < est.judge_low_usd


def test_estimate_for_an_unpriced_judge_is_unknown(dataset, tax):
    est = estimate_calibration_cost(dataset, tax, CLS, "some-unknown-model")
    assert est.judge_low_usd is None and est.total_high_usd is None
