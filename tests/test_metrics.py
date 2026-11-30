"""Tests for triage/metrics.py: pure functions, numbers worked out by hand.

The main example (labels a, b, c; "needs_human" is a prediction that is never
a gold label):

    gold = [a, a, b, c]
    pred = [a, b, b, needs_human]

    a: TP 1, FP 0, FN 1 -> P 1.0, R 0.5, F1 2/3
    b: TP 1, FP 1, FN 0 -> P 0.5, R 1.0, F1 2/3
    c: TP 0, FP 0, FN 1 -> P 0.0, R 0.0, F1 0
    macro-F1 = (2/3 + 2/3 + 0) / 3 = 0.444...
    accuracy = 2 / 4 = 0.5
"""

import pytest

from triage.metrics import (
    accuracy,
    calibration,
    confusion,
    macro_f1,
    per_label,
    percentile,
    set_prf,
)

GOLD = ["a", "a", "b", "c"]
PRED = ["a", "b", "b", "needs_human"]
LABELS = ["a", "b", "c"]


def test_accuracy():
    assert accuracy(GOLD, PRED) == 0.5
    assert accuracy([], []) == 0.0  # nothing to score


def test_lengths_must_match():
    with pytest.raises(ValueError):
        accuracy(["a"], ["a", "b"])


def test_per_label_precision_recall_f1():
    scores = per_label(GOLD, PRED, LABELS)
    a, b, c = scores["a"], scores["b"], scores["c"]
    assert (a.precision, a.recall, a.support) == (1.0, 0.5, 2)
    assert a.f1 == pytest.approx(2 / 3)
    assert (b.precision, b.recall, b.support) == (0.5, 1.0, 1)
    assert b.f1 == pytest.approx(2 / 3)
    assert (c.precision, c.recall, c.f1, c.support) == (0.0, 0.0, 0.0, 1)


def test_macro_f1_averages_labels_that_have_gold_emails():
    assert macro_f1(GOLD, PRED, LABELS) == pytest.approx(4 / 9)


def test_macro_f1_skips_a_label_with_no_gold_emails():
    # "d" has no gold emails and is never predicted: it would only drag the
    # average down with an undefined 0, so it is left out.
    assert macro_f1(GOLD, PRED, [*LABELS, "d"]) == pytest.approx(4 / 9)


def test_predicting_a_label_with_no_gold_emails_still_costs_precision():
    scores = per_label(["a"], ["d"], ["a", "d"])
    assert scores["d"].precision == 0.0  # 1 false positive
    assert scores["a"].recall == 0.0


def test_perfect_scores():
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0


def test_confusion_counts_gold_rows_by_predicted_columns():
    m = confusion(GOLD, PRED, LABELS)
    assert m["a"] == {"a": 1, "b": 1, "c": 0, "needs_human": 0}
    assert m["b"] == {"a": 0, "b": 1, "c": 0, "needs_human": 0}
    assert m["c"] == {"a": 0, "b": 0, "c": 0, "needs_human": 1}


def test_confusion_adds_unexpected_predictions_as_columns():
    m = confusion(["a"], ["zzz"], ["a"])
    assert m["a"]["zzz"] == 1


# --- Signals: sets per email, micro precision/recall ----------------------------------


def test_set_prf():
    gold = [{"churn_risk"}, set(), {"churn_risk"}, set()]
    pred = [{"churn_risk"}, {"churn_risk"}, set(), set()]
    s = set_prf(gold, pred)
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)
    assert (s.precision, s.recall) == (0.5, 0.5)


def test_set_prf_with_nothing_predicted_or_expected():
    s = set_prf([set(), set()], [set(), set()])
    assert (s.tp, s.fp, s.fn, s.precision, s.recall) == (0, 0, 0, 0.0, 0.0)


# --- Latency percentiles (nearest rank) ----------------------------------------------


def test_percentile_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 100
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None


# --- Confidence calibration -------------------------------------------------------------


def test_calibration_buckets():
    conf = [0.95, 0.92, 0.85, 0.55, None]  # None: no model answered, skipped
    right = [True, False, True, True, False]
    rows = calibration(conf, right, edges=[0.0, 0.6, 0.9, 1.0])
    assert [(r.low, r.high, r.n) for r in rows] == [(0.0, 0.6, 1), (0.6, 0.9, 1), (0.9, 1.0, 2)]
    assert [r.accuracy for r in rows] == [1.0, 1.0, 0.5]
    assert rows[2].mean_confidence == pytest.approx(0.935)


def test_calibration_top_edge_is_included():
    rows = calibration([1.0], [True], edges=[0.0, 0.5, 1.0])
    assert rows[1].n == 1


def test_calibration_empty_bucket_has_no_accuracy():
    rows = calibration([0.95], [True], edges=[0.0, 0.5, 1.0])
    assert (rows[0].n, rows[0].accuracy, rows[0].mean_confidence) == (0, None, None)
