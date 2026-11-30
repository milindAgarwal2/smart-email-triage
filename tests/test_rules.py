"""Tests for triage/rules.py: code rules that run after the classifier
(PLAN.md §6 v0.2, F-11, F-35, D27).

Rules can only RAISE urgency, never lower it, and never change the category.
The one exception: `critical` is reserved for the safety category, so the
model's `critical` on any other category is capped at `high` (D27).
"""

from pathlib import Path

import pytest

from triage.rules import apply_rules, find_extreme_temperature, find_vulnerable
from triage.schemas import ClassifierOutput, Urgency
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


def out(category="emergency", subtype="no_heat", urgency="normal", **kw) -> ClassifierOutput:
    data = {
        "category": category,
        "subtype": subtype,
        "urgency": urgency,
        "sentiment": "negative",
        "confidence": 0.9,
    }
    data.update(kw)
    return ClassifierOutput.model_validate(data)


# --- Vulnerable occupants --------------------------------------------------------

VULNERABLE = [
    "We have a newborn baby at home.",
    "My 84-year-old mother lives with us.",
    "my elderly father is staying here",
    "my wife is on oxygen",
    "he's on dialysis three times a week",
    "I'm pregnant and it's miserable",
    "Our two dogs are stuck inside all day",
    "the toddler can't sleep",
    "she uses a wheelchair",
]

NOT_VULNERABLE = [
    "Furnace stopped working last night.",
    "My 34-year-old brother says it's the thermostat.",
    "Can you send the invoice again?",
    "hot dog stand on the corner",
]


@pytest.mark.parametrize("text", VULNERABLE)
def test_finds_vulnerable(text):
    assert find_vulnerable(text)


@pytest.mark.parametrize("text", NOT_VULNERABLE)
def test_no_vulnerable(text):
    assert find_vulnerable(text) is None


# --- Extreme temperatures (cold <= 32 F, hot >= 95 F) ------------------------------

EXTREME = [
    "It's 15 degrees outside.",
    "it is -5°F this morning",
    "minus 10 tonight",
    "10 below zero",
    "it's freezing in here",
    "we're in the middle of a heat wave",
    "101 degrees in the shade",
    "it's 38°C today",  # = 100.4 F
    "triple digits all week",
]

NOT_EXTREME = [
    "Thermostat is set to 68 degrees.",
    "The house is 60-65 degrees.",
    "It's 80° upstairs.",
    "The AC coil keeps freezing up.",  # a repair symptom, not the weather
    "Tune-up please, nothing urgent.",
]


@pytest.mark.parametrize("text", EXTREME)
def test_finds_extreme_temperature(text):
    assert find_extreme_temperature(text)


@pytest.mark.parametrize("text", NOT_EXTREME)
def test_no_extreme_temperature(text):
    assert find_extreme_temperature(text) is None


# --- Urgency floor (F-11): system down + vulnerable or extreme temp -> high ----------


def test_floor_raises_no_heat_with_infant(tax):
    r = apply_rules(out(urgency="normal"), tax, "No heat and we have a newborn.")
    assert r.urgency == Urgency.HIGH
    assert any("newborn" in a for a in r.adjustments)


def test_floor_uses_classifier_extracted_flag(tax):
    o = out(urgency="low", extracted={"vulnerable_occupant": True})
    r = apply_rules(o, tax, "Furnace is out.")
    assert r.urgency == Urgency.HIGH


def test_floor_raises_no_cooling_in_heat(tax):
    r = apply_rules(out(subtype="no_cooling"), tax, "AC died, it's 102 degrees.")
    assert r.urgency == Urgency.HIGH


def test_floor_needs_system_down(tax):
    # Same words, but a water leak is not "system down" in hvac.yaml.
    r = apply_rules(out(subtype="water_leak"), tax, "Leak, and we have a newborn.")
    assert r.urgency == Urgency.NORMAL
    r = apply_rules(out(category="repair", subtype="noise"), tax, "Noisy, newborn at home.")
    assert r.urgency == Urgency.NORMAL


def test_floor_counts_an_unknown_subtype_as_maybe_down(tax):
    # Rules-only mode has no subtype; the floor errs towards raising (D37).
    r = apply_rules(out(subtype=None), tax, "We have no heat and a newborn at home.")
    assert r.urgency == Urgency.HIGH


def test_floor_needs_a_reason(tax):
    r = apply_rules(out(urgency="normal"), tax, "Furnace stopped, it's 60 degrees.")
    assert r.urgency == Urgency.NORMAL
    assert r.adjustments == ()


def test_floor_never_lowers(tax):
    r = apply_rules(out(urgency="high"), tax, "No heat, newborn at home.")
    assert r.urgency == Urgency.HIGH
    assert r.adjustments == ()  # nothing changed, nothing to explain


def test_floor_never_gives_critical(tax):
    text = "No heat, 10 below zero, newborn and my 90-year-old dad on oxygen."
    assert apply_rules(out(urgency="low"), tax, text).urgency == Urgency.HIGH


def test_no_floor_config_means_no_floor(tax):
    data = tax.model_dump(mode="json")
    data.pop("urgency_floor")
    plain = type(tax).model_validate(data)
    r = apply_rules(out(urgency="normal"), plain, "No heat and we have a newborn.")
    assert r.urgency == Urgency.NORMAL


# --- Critical is reserved for safety (D27) ------------------------------------------


def test_critical_on_non_safety_is_capped_at_high(tax):
    r = apply_rules(out(urgency="critical"), tax, "Furnace is out!!!")
    assert r.urgency == Urgency.HIGH
    assert any("reserved for safety" in a for a in r.adjustments)


def test_safety_category_is_always_critical(tax):
    o = out(category="safety_hazard", subtype="gas_smell", urgency="normal")
    r = apply_rules(o, tax, "Faint odd smell near the furnace.")
    assert r.urgency == Urgency.CRITICAL


# --- Signals (F-35) -------------------------------------------------------------------


def churn(**kw) -> ClassifierOutput:
    hit = {"id": "churn_risk", "evidence": "I'm calling someone else"}
    return out(category="repair", subtype="short_cycling", signals=[hit], **kw)


def test_signal_adds_notify_and_raises_urgency(tax):
    r = apply_rules(churn(urgency="normal"), tax, "Third visit. I'm calling someone else.")
    assert r.notify == ("manager_slack",)
    assert r.urgency == Urgency.HIGH
    assert any("churn_risk" in a for a in r.adjustments)


def test_signal_never_lowers_urgency(tax):
    o = churn(urgency="high")
    r = apply_rules(o, tax, "...")
    assert r.urgency == Urgency.HIGH
    assert r.notify == ("manager_slack",)


def test_no_signal_no_notify(tax):
    r = apply_rules(out(category="repair", subtype="noise"), tax, "It rattles.")
    assert r.notify == ()


def test_rules_never_change_the_classifier_output(tax):
    o = churn(urgency="normal")
    before = o.model_dump()
    apply_rules(o, tax, "No heat and we have a newborn.")
    assert o.model_dump() == before


# --- Signal SLA cap (D36): shortens the route's SLA, never lengthens it -------------


def test_signal_shortens_a_long_sla(tax):
    o = out(category="billing", subtype="dispute", signals=[{"id": "churn_risk"}])
    r = apply_rules(o, tax, "Charged twice AGAIN. I'm disputing it with my bank.")
    assert r.sla_minutes == 60  # billing route is 1440
    assert "sla 1440->60: signal churn_risk" in r.adjustments


def test_signal_never_lengthens_a_short_sla(tax):
    o = out(urgency="high", signals=[{"id": "churn_risk"}])  # emergency route: 15 min
    r = apply_rules(o, tax, "No heat again. Third time.")
    assert r.sla_minutes == 15
    assert not any(a.startswith("sla") for a in r.adjustments)


def test_no_signal_keeps_category_sla(tax):
    r = apply_rules(out(category="billing", subtype="invoice", urgency="low"), tax, "Invoice?")
    assert r.sla_minutes == 1440
    assert r.adjustments == ()
