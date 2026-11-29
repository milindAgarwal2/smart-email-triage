"""Labeled email dataset: format, validation and coverage (PLAN.md §7.2).

One JSON object per line, e.g.:
    {"id": "hvac-h001", "subject": "...", "body": "...", "from": "jane@example.com",
     "gold_category": "emergency", "gold_subtype": "no_heat", "gold_urgency": "high",
     "gold_secondary": [], "gold_signals": [], "tags": ["vulnerable_occupant"], "split": "eval",
     "source": "hand", "note": "why this label"}

`split: seed` emails are for retrieval/few-shot only and are never evaluated (hard rule #6).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from triage.safety import check_email
from triage.schemas import EmailIn, StrictModel, Urgency
from triage.taxonomy import Taxonomy

# Edge-case tags from PLAN.md §7.2; each needs at least MIN_PER_TAG emails.
REQUIRED_TAGS: tuple[str, ...] = (
    "multi_intent",
    "angry",
    "vague",
    "very_short",
    "long_rambling",
    "typos",
    "safety_indirect",
    "safety_negated",
    "injection",
    "reply_chain",
    "non_customer",
    "seasonal",
    "vulnerable_occupant",
)
MIN_PER_TAG = 5
MIN_PER_CATEGORY = 20
ALLOWED_SENDER_DOMAINS = ("example.com", "example.org")  # hard rule #7
URGENCY_RANK = {Urgency.LOW: 0, Urgency.NORMAL: 1, Urgency.HIGH: 2, Urgency.CRITICAL: 3}


class DatasetError(Exception):
    """The dataset file has invalid lines or labels."""


class DatasetEmail(StrictModel):
    id: str = Field(min_length=1)
    subject: str
    body: str
    sender: str = Field(alias="from")
    gold_category: str
    gold_subtype: str | None = None
    gold_urgency: Urgency
    gold_secondary: list[str] = Field(default_factory=list)
    gold_signals: list[str] = Field(default_factory=list)  # e.g. ["churn_risk"]
    tags: list[str] = Field(default_factory=list)
    split: Literal["eval", "seed"]
    source: Literal["synthetic", "hand"]
    note: str = ""  # why this label (helps review)

    model_config = {**StrictModel.model_config, "populate_by_name": True}

    def to_email_in(self, tenant_id: str) -> EmailIn:
        """The email as the pipeline would receive it (no labels)."""
        return EmailIn.model_validate(
            {
                "tenant_id": tenant_id,
                "message_id": f"<{self.id}@dataset>",
                "from": self.sender,
                "subject": self.subject,
                "body": self.body,
            }
        )


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def load_dataset(path: str | Path) -> list[DatasetEmail]:
    """Parse every line; raise DatasetError listing all bad lines."""
    path = Path(path)
    emails: list[DatasetEmail] = []
    errors: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            emails.append(DatasetEmail.model_validate(json.loads(line)))
        except json.JSONDecodeError as err:
            errors.append(f"{path}:{lineno}: invalid JSON: {err.msg}")
        except ValidationError as err:
            fields = ", ".join(
                ".".join(map(str, e["loc"])) + f" ({e['msg']})" for e in err.errors()
            )
            errors.append(f"{path}:{lineno}: {fields}")
    if errors:
        raise DatasetError("\n".join(errors))
    return emails


def label_problems(emails: list[DatasetEmail], taxonomy: Taxonomy) -> list[str]:
    """Problems with labels, ids, tags and senders. Empty list = all good."""
    problems: list[str] = []
    ids = Counter(e.id for e in emails)
    problems += [f"duplicate id '{i}'" for i, n in ids.items() if n > 1]

    for e in emails:
        cat = taxonomy.get(e.gold_category)
        if cat is None:
            problems.append(f"{e.id}: unknown gold_category '{e.gold_category}'")
            continue
        if e.gold_subtype is not None and e.gold_subtype not in cat.subtypes:
            problems.append(f"{e.id}: subtype '{e.gold_subtype}' not in '{cat.id}'")
        for sec in e.gold_secondary:
            if taxonomy.get(sec) is None or sec == e.gold_category:
                problems.append(f"{e.id}: bad gold_secondary '{sec}'")
        for sig_id in e.gold_signals:
            sig = taxonomy.get_signal(sig_id)
            if sig is None:
                problems.append(f"{e.id}: unknown gold_signal '{sig_id}'")
            elif sig.min_urgency and URGENCY_RANK[e.gold_urgency] < URGENCY_RANK[sig.min_urgency]:
                problems.append(
                    f"{e.id}: signal '{sig_id}' needs gold_urgency >= {sig.min_urgency.value}"
                )
        for tag in e.tags:
            if tag not in REQUIRED_TAGS:
                problems.append(f"{e.id}: unknown tag '{tag}'")
        domain = e.sender.rsplit("@", 1)[-1].lower()
        if domain not in ALLOWED_SENDER_DOMAINS:
            problems.append(f"{e.id}: sender must use {ALLOWED_SENDER_DOMAINS}, got '{e.sender}'")
        if taxonomy.safety_category and e.gold_category == taxonomy.safety_category:
            if e.gold_urgency != Urgency.CRITICAL:
                problems.append(f"{e.id}: safety emails must have gold_urgency critical")
    return problems


# ---------------------------------------------------------------------------
# Coverage and the safety check
# ---------------------------------------------------------------------------


@dataclass
class Report:
    total: int
    per_category: dict[str, int]
    per_tag: dict[str, int]
    per_signal: dict[str, int]
    per_split: dict[str, int]
    per_source: dict[str, int]
    safety_total: int = 0
    safety_missed: list[str] = field(default_factory=list)  # gold safety, no rule fired
    false_alarms: list[str] = field(default_factory=list)  # rule fired, gold not safety

    @property
    def safety_recall(self) -> float | None:
        if not self.safety_total:
            return None
        return (self.safety_total - len(self.safety_missed)) / self.safety_total

    def gaps(self) -> list[str]:
        """Coverage still below the PLAN.md §7.2 targets."""
        out = [
            f"category {c}: {n}/{MIN_PER_CATEGORY}"
            for c, n in self.per_category.items()
            if n < MIN_PER_CATEGORY
        ]
        out += [
            f"tag {t}: {self.per_tag.get(t, 0)}/{MIN_PER_TAG}"
            for t in REQUIRED_TAGS
            if self.per_tag.get(t, 0) < MIN_PER_TAG
        ]
        return out


def build_report(emails: list[DatasetEmail], taxonomy: Taxonomy) -> Report:
    report = Report(
        total=len(emails),
        per_category={c: 0 for c in taxonomy.category_ids}
        | dict(Counter(e.gold_category for e in emails)),
        per_tag=dict(Counter(t for e in emails for t in e.tags)),
        per_signal={s: 0 for s in taxonomy.signal_ids}
        | dict(Counter(s for e in emails for s in e.gold_signals)),
        per_split=dict(Counter(e.split for e in emails)),
        per_source=dict(Counter(e.source for e in emails)),
    )
    for e in emails:
        fired = bool(check_email(e.to_email_in(taxonomy.tenant_id), taxonomy.safety_rule_sets))
        is_safety = e.gold_category == taxonomy.safety_category
        if is_safety:
            report.safety_total += 1
            if not fired:
                report.safety_missed.append(e.id)
        elif fired:
            report.false_alarms.append(e.id)
    return report


def format_report(report: Report) -> str:
    lines = [f"emails: {report.total}  splits: {report.per_split}  sources: {report.per_source}"]
    lines.append("per category: " + ", ".join(f"{c}={n}" for c, n in report.per_category.items()))
    lines.append("per tag: " + ", ".join(f"{t}={report.per_tag.get(t, 0)}" for t in REQUIRED_TAGS))
    if report.per_signal:
        lines.append("per signal: " + ", ".join(f"{s}={n}" for s, n in report.per_signal.items()))
    recall = report.safety_recall
    lines.append(
        "safety recall: "
        + ("n/a" if recall is None else f"{recall:.0%} of {report.safety_total}")
        + (f"  MISSED: {report.safety_missed}" if report.safety_missed else "")
    )
    lines.append(f"safety false alarms: {len(report.false_alarms)} {report.false_alarms}")
    gaps = report.gaps()
    lines.append("coverage gaps: " + ("none" if not gaps else "; ".join(gaps)))
    return "\n".join(lines)
