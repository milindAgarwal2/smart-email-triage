"""Code rules that run AFTER the classifier (PLAN.md §6 v0.2; F-11, F-35, D27).

    rules = apply_rules(classifier_output, taxonomy, email_text)
    rules.urgency       # final urgency
    rules.notify        # extra notify targets (from signals)
    rules.sla_minutes   # final SLA (the category route's, maybe shortened by a signal)
    rules.adjustments   # one line per change, for the decision log

What they do, in this order:
1. Safety category -> urgency `critical`. `critical` on any other category ->
   `high` (D27: critical is reserved for safety, so the on-call page stays
   meaningful). This is the only rule that can lower urgency.
2. Urgency floor (F-11): if the taxonomy's `urgency_floor` says this label
   means "system down", and someone vulnerable is home or the temperature is
   extreme, raise urgency to at least `min_urgency` (never `critical`).
3. Signals (F-35): each signal adds its `notify` targets, raises urgency
   to at least its `min_urgency`, and caps the SLA at its `max_sla_minutes`
   (D36; it can shorten the SLA, never lengthen it).

The category is never changed, and the classifier's output is not modified:
the eval can compare the model's urgency with the final one.

Which labels mean "system down" comes from the YAML (hard rule #2). The word
lists below are about people and weather, so they are the same for every
business. They can only raise urgency to `high`, so a false match is cheap
(one email handled sooner) and a missed one still has the model's own urgency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from triage.safety import normalize
from triage.schemas import ClassifierOutput, Urgency
from triage.taxonomy import Taxonomy

RANK = {Urgency.LOW: 0, Urgency.NORMAL: 1, Urgency.HIGH: 2, Urgency.CRITICAL: 3}

COLD_MAX_F = 32  # at or below: extreme cold
HOT_MIN_F = 95  # at or above: extreme heat


@dataclass(frozen=True)
class RulesResult:
    urgency: Urgency
    notify: tuple[str, ...]  # extra targets, added to the category route's notify
    sla_minutes: int  # final SLA; never longer than the category route's
    adjustments: tuple[str, ...]  # human-readable, e.g. "urgency normal->high: ..."


# ---------------------------------------------------------------------------
# Vulnerable occupants: infants, elderly, medical needs, pets
# ---------------------------------------------------------------------------

_VULNERABLE = re.compile(
    r"\b("
    r"(?:new ?born|infant|bab(?:y|ies)|toddlers?|pregnant)"
    r"|(?:elderly|grand(?:ma|pa|mother|father|parents?)|senior citizens?)"
    r"|(?:[7-9]\d|1[01]\d)[ -]year[ -]old"  # aged 70 to 119
    r"|(?:on oxygen|oxygen (?:tank|machine|concentrator)|dialysis|chemo(?:therapy)?"
    r"|disabled|disability|wheelchair|bed ?ridden|hospice|medical condition"
    r"|heart condition|copd|asthma)"
    r"|(?:dogs?|cats?|puppy|puppies|kittens?|pets?)"
    r")\b"
)
_NOT_PET = re.compile(r"\bhot dogs?\b")


def find_vulnerable(text: str) -> str | None:
    """The first phrase showing a vulnerable occupant, or None."""
    norm = _NOT_PET.sub(" ", normalize(text))
    match = _VULNERABLE.search(norm)
    return match.group(0) if match else None


# ---------------------------------------------------------------------------
# Extreme temperatures
# ---------------------------------------------------------------------------

# "15 degrees", "-5°f", "minus 10 °", "38°c", "101 deg". A "-" right after a
# digit is a range ("60-65 degrees"), not a minus sign.
_DEGREES = re.compile(
    r"(?:(?<![\w])(?P<neg>-|minus\s+))?(?P<num>\d{1,3})\s*"
    r"(?:°|º|degrees?\b|deg\b)\s*(?P<unit>celsius|fahrenheit|c\b|f\b)?"
)
# "10 below", "minus 10 tonight", "minus 10" with no unit.
_BELOW = re.compile(r"\b(\d{1,3})\s+below\b|\bminus\s+\d{1,3}\b")
_WEATHER_WORDS = re.compile(
    r"\b("
    r"freezing(?!\s+(?:up|over))|below zero|sub-?zero|frigid|polar vortex"
    r"|heat ?wave|heat advisory|sweltering|scorching|triple digits"
    r")\b"
)


def _to_fahrenheit(value: float, unit: str | None) -> float:
    if unit and unit.startswith("c"):
        return value * 9 / 5 + 32
    return value  # US business: a bare number is Fahrenheit


def find_extreme_temperature(text: str) -> str | None:
    """The first phrase showing extreme cold or heat, or None."""
    norm = normalize(text)
    for m in _DEGREES.finditer(norm):
        value = float(m["num"]) * (-1 if m["neg"] else 1)
        f = _to_fahrenheit(value, m["unit"])
        if f <= COLD_MAX_F or f >= HOT_MIN_F:
            return m.group(0).strip()
    for pattern in (_BELOW, _WEATHER_WORDS):
        m = pattern.search(norm)
        if m:
            return m.group(0)
    return None


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _is_system_down(out: ClassifierOutput, taxonomy: Taxonomy) -> bool:
    floor = taxonomy.urgency_floor
    if floor is None or out.category not in floor.system_down:
        return False
    subtypes = floor.system_down[out.category]
    # An unknown subtype (e.g. rules-only mode) counts as "maybe down": the
    # floor only raises urgency, so erring this way is safe (D37).
    return not subtypes or out.subtype is None or out.subtype in subtypes


def apply_rules(out: ClassifierOutput, taxonomy: Taxonomy, text: str) -> RulesResult:
    """Apply the post-classifier rules. `text` is the email subject + body."""
    urgency = Urgency(out.urgency)
    adjustments: list[str] = []
    notify: list[str] = []
    category = taxonomy.get(out.category)
    if category is None:  # already rejected by check_classifier_output; be safe
        raise ValueError(f"unknown category '{out.category}'")
    sla = category.route.sla_minutes

    def set_urgency(new: Urgency, why: str) -> None:
        nonlocal urgency
        if new != urgency:
            adjustments.append(f"urgency {urgency.value}->{new.value}: {why}")
            urgency = new

    def raise_to(level: Urgency, why: str) -> None:
        if RANK[level] > RANK[urgency]:
            set_urgency(level, why)

    # 1. critical <=> safety category (D27)
    if taxonomy.safety_category and out.category == taxonomy.safety_category:
        raise_to(Urgency.CRITICAL, f"category '{out.category}' is the safety category")
    elif urgency == Urgency.CRITICAL:
        set_urgency(Urgency.HIGH, "critical is reserved for safety (D27)")

    # 2. Urgency floor (F-11)
    floor = taxonomy.urgency_floor
    if floor is not None and _is_system_down(out, taxonomy):
        reason = None
        if out.extracted.vulnerable_occupant:
            reason = "vulnerable occupant (classifier)"
        elif phrase := find_vulnerable(text):
            reason = f"vulnerable occupant ('{phrase}')"
        elif phrase := find_extreme_temperature(text):
            reason = f"extreme temperature ('{phrase}')"
        if reason:
            raise_to(floor.min_urgency, f"system down + {reason}")

    # 3. Signals (F-35)
    for hit in out.signals:
        signal = taxonomy.get_signal(hit.id)
        if signal is None:  # already dropped by check_classifier_output; be safe
            continue
        for target in signal.notify:
            if target not in notify:
                notify.append(target)
        if signal.min_urgency is not None:
            raise_to(signal.min_urgency, f"signal {signal.id}")
        if signal.max_sla_minutes is not None and signal.max_sla_minutes < sla:
            adjustments.append(f"sla {sla}->{signal.max_sla_minutes}: signal {signal.id}")
            sla = signal.max_sla_minutes

    return RulesResult(
        urgency=urgency, notify=tuple(notify), sla_minutes=sla, adjustments=tuple(adjustments)
    )
