"""Scoring functions for the eval (PLAN.md §7.3). Pure: lists in, numbers out.

    accuracy(gold, pred)
    per_label(gold, pred, labels)   # {label: Scores(precision, recall, f1, support)}
    macro_f1(gold, pred, labels)
    confusion(gold, pred, labels)   # {gold label: {predicted label: count}}
    set_prf(gold_sets, pred_sets)   # signals: several (or no) ids per email
    percentile(values, p)           # latency p50 / p95
    calibration(confidences, correct, edges)

A prediction may be a label that is never gold (e.g. "needs_human"): it counts
as a miss for the gold label (lower recall). Any 0/0 is reported as 0.0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

FALLBACK_COLUMN = "needs_human"


def _check(gold: Sequence[object], pred: Sequence[object]) -> None:
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items but pred has {len(pred)}")


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    _check(gold, pred)
    return _ratio(sum(g == p for g, p in zip(gold, pred, strict=True)), len(gold))


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float
    support: int  # gold emails with this label


def per_label(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> dict[str, Scores]:
    _check(gold, pred)
    scores: dict[str, Scores] = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        f1 = _ratio(2 * tp, 2 * tp + fp + fn)  # same as 2PR/(P+R), without 0/0
        scores[label] = Scores(precision, recall, f1, tp + fn)
    return scores


def macro_f1(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float:
    """Mean F1 over the labels that have at least one gold email."""
    scores = [s for s in per_label(gold, pred, labels).values() if s.support]
    return sum(s.f1 for s in scores) / len(scores) if scores else 0.0


def confusion(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Rows are gold labels, columns are predictions (plus needs_human and any surprise)."""
    _check(gold, pred)
    columns = [*labels, FALLBACK_COLUMN]
    columns += sorted({p for p in pred if p not in columns})
    matrix = {g: dict.fromkeys(columns, 0) for g in labels}
    for g, p in zip(gold, pred, strict=True):
        if g in matrix:
            matrix[g][p] += 1
    return matrix


@dataclass(frozen=True)
class SetScores:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float


def set_prf(gold: Sequence[set[str]], pred: Sequence[set[str]]) -> SetScores:
    """Micro precision/recall when each email has a set of ids (signals)."""
    _check(gold, pred)
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    fp = sum(len(p - g) for g, p in zip(gold, pred, strict=True))
    fn = sum(len(g - p) for g, p in zip(gold, pred, strict=True))
    return SetScores(tp, fp, fn, _ratio(tp, tp + fp), _ratio(tp, tp + fn))


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least p% at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class Bucket:
    low: float
    high: float
    n: int
    accuracy: float | None  # None when the bucket is empty
    mean_confidence: float | None


DEFAULT_EDGES = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def calibration(
    confidences: Sequence[float | None],
    correct: Sequence[bool],
    edges: Sequence[float] = DEFAULT_EDGES,
) -> list[Bucket]:
    """Confidence bucket -> how often the answer was actually right.

    Buckets are [low, high), except the last, which includes 1.0. Emails with
    no confidence (safety rule, keywords, fallback) are skipped.
    """
    _check(confidences, correct)
    buckets: list[Bucket] = []
    for i, (low, high) in enumerate(zip(edges, edges[1:], strict=False)):
        last = i == len(edges) - 2
        inside = [
            (c, ok)
            for c, ok in zip(confidences, correct, strict=True)
            if c is not None and low <= c and (c < high or (last and c <= high))
        ]
        n = len(inside)
        buckets.append(
            Bucket(
                low,
                high,
                n,
                _ratio(sum(ok for _, ok in inside), n) if n else None,
                sum(c for c, _ in inside) / n if n else None,
            )
        )
    return buckets
