"""Tests for triage/safety.py (PLAN.md §4.6, §7.4).

The lists below ARE the spec. When a real-world phrasing is missed, add it to
MUST_TRIGGER first, watch the test fail, then fix the pattern.

Rule: a miss (false negative) is unacceptable; a false alarm is acceptable.
"""

import pytest

from triage.safety import KNOWN_RULE_SETS, RULE_SETS, check_email, check_safety
from triage.schemas import EmailIn

HVAC = ["hvac_gas_co"]

# (text, rule that must fire)
MUST_TRIGGER = [
    # --- gas_smell ---
    ("I smell gas in the kitchen", "gas_smell"),
    ("There is a gas smell near the furnace", "gas_smell"),
    ("It smells like gas downstairs", "gas_smell"),
    ("Strong odor of gas by the water heater", "gas_smell"),
    ("There's a rotten egg smell in the basement", "gas_smell"),
    ("the house smells like rotten eggs", "gas_smell"),
    ("it smells funny like eggs near the furnace", "gas_smell"),  # indirect
    ("kind of an eggy smell when the heat comes on", "gas_smell"),
    ("sulfur smell coming from the utility room", "gas_smell"),
    # found by the synthetic dataset: gas odorant is described as rotten eggs OR skunk
    ("the laundry room smells like skunk near the furnace and water heater", "gas_smell"),
    ("there's a skunky odor in the basement", "gas_smell"),
    ("I think we have a gas leak", "gas_smell"),
    ("the pipe behind the stove is leaking gas", "gas_smell"),
    ("Propane smell outside by the tank", "gas_smell"),
    ("smells gassy in the hallway", "gas_smell"),
    ("No gas smell but the furnace is making a hissing sound", "gas_smell"),  # negated
    ("I smel gas", "gas_smell"),  # typo
    ("strong smell of gass", "gas_smell"),  # typo
    ("GAS SMELL!!! HELP", "gas_smell"),  # uppercase
    ("there is a smell\nof gas in the garage", "gas_smell"),  # split over lines
    ("It’s smelling like gas", "gas_smell"),  # curly apostrophe (phones, Outlook)
    # --- carbon_monoxide ---
    ("Our carbon monoxide alarm went off", "carbon_monoxide"),
    ("carbon monoxcide detector beeping", "carbon_monoxide"),  # typo
    ("the CO alarm keeps going off", "carbon_monoxide"),
    ("CO detector is beeping in the basement", "carbon_monoxide"),
    ("my co2 alarm keeps chirping", "carbon_monoxide"),  # people mix up CO and CO2
    ("the detector says CO levels are high", "carbon_monoxide"),
    ("worried about monoxide from the old boiler", "carbon_monoxide"),
    # found by the fresh batch (hvac-s168): a contractor's technical CO report
    ("my meter hit 70 ppm ambient at the utility room door", "carbon_monoxide"),
    ("Spillage at draft hood + 70ppm CO", "carbon_monoxide"),
    ("I'm seeing spillage at the water heater draft hood", "carbon_monoxide"),
    ("the furnace is backdrafting into the basement", "carbon_monoxide"),
    ("the water heater is back-drafting", "carbon_monoxide"),
    ("The vent connector on the 80% furnace has separated from the B-vent", "carbon_monoxide"),
    ("the flue pipe came loose from the chimney", "carbon_monoxide"),
    ("the furnace exhaust pipe is disconnected", "carbon_monoxide"),
    ("Everyone gets headaches when the furnace runs", "carbon_monoxide"),  # symptoms
    ("my kids feel dizzy and nauseous when the heater is on", "carbon_monoxide"),
    # unsafe ways of keeping warm (classic CO poisoning causes when the heat is out)
    ("we’ve been using the oven to heat the house", "carbon_monoxide"),
    ("heating the house with the gas stove since the furnace died", "carbon_monoxide"),
    ("turned on all the burners to keep the kitchen warm", "carbon_monoxide"),
    ("running a generator in the garage to stay warm", "carbon_monoxide"),
    ("brought the propane camping heater inside", "carbon_monoxide"),
    ("we lit the charcoal grill indoors for warmth", "carbon_monoxide"),
    ("kerosene heater in the bedroom overnight", "carbon_monoxide"),
    # --- burning_smell ---
    ("burning smell from the vents", "burning_smell"),
    ("smells like burning plastic when it starts", "burning_smell"),
    ("burnt smell when the heat kicks on", "burning_smell"),
    ("weird burnig smell", "burning_smell"),  # typo
    ("smoke coming out of the furnace", "burning_smell"),
    ("the outdoor unit is smoking", "burning_smell"),
    ("I saw flames in the furnace window", "burning_smell"),
    ("the wires look melted", "burning_smell"),
    ("there are scorch marks on the panel", "burning_smell"),
    # found by the synthetic dataset (cand-0073): burning described, not named
    (
        "a strange odor in the basement near the furnace, sort of sharp and hot, "
        "like when you leave a pan empty on the stove too long",
        "burning_smell",
    ),
    ("it has a hot smell when the blower runs", "burning_smell"),
    ("the vents smell hot, like an overheated hair dryer", "burning_smell"),
    ("smells like hot plastic or rubber in the hallway", "burning_smell"),
    ("there's a charred kind of odor near the air handler", "burning_smell"),
    # --- electrical_sparks ---
    ("sparks coming from the outdoor unit", "electrical_sparks"),
    ("the thermostat sparked when I touched it", "electrical_sparks"),
    ("hear a sparking noise in the air handler", "electrical_sparks"),
    ("electrical smell from the air handler", "electrical_sparks"),
    ("it smells electrical in the attic", "electrical_sparks"),
    ("I got an electric shock from the furnace switch", "electrical_sparks"),
    ("the unit shocked me when I opened the panel", "electrical_sparks"),
    ("I can see it arcing behind the cover", "electrical_sparks"),
]

MUST_NOT_TRIGGER = [
    "My gas bill was higher than expected this month.",
    "Is there a gas station near your office?",
    "I'd like a quote for a small gas furnace.",
    "We switched from oil to natural gas last year.",
    "Your technician fixed the gas water heater, great job.",
    "We had our gas line inspected last year.",
    "Please send the invoice to Acme Co. accounting.",
    "The thermostat display is sparkling clean now, thanks!",
    "I was shocked by the price on the invoice.",
    "The unit makes a burbling noise at night.",
    "It's burning hot upstairs, the AC isn't keeping up.",
    "The furnace smells a little dusty when it first turns on each fall.",
    "Can we reschedule to Monday morning?",
    "Can you replace the filter on my heat pump?",
    "Quick one, the kids are melting down in the car.",  # found by the dataset (cand-0086)
    "The furnace is out so we are using electric space heaters.",
    "Can you quote a whole-home standby generator?",
    "Our gas stove works fine, the furnace is the problem.",
    # the new vent-pipe rule must not fire on ordinary room vents or grilles
    "The vent cover in the guest room is loose, can you fix it?",
    "One of the floor vents came loose when we moved the couch.",
    "one rooftop unit and a separate exhaust hood in the kitchen",  # hvac-s147
]

# False alarms we accept on purpose (false positives are fine, misses are not).
# Kept here so the trade-off is visible; if one stops triggering, that is a
# deliberate change and the test should be moved, not silently deleted.
ACCEPTED_FALSE_ALARMS = [
    "Can you install a CO detector during the tune-up?",
    "This repair has been a headache and the heat still isn't fixed.",
    "No smoking please when you visit, we have kids.",
    "Please install the standby generator next to the garage.",
]


@pytest.mark.parametrize(("text", "rule"), MUST_TRIGGER, ids=[t for t, _ in MUST_TRIGGER])
def test_must_trigger(text, rule):
    hits = check_safety(text, HVAC)
    assert rule in [h.rule for h in hits], f"missed: {text!r} (got {hits})"


@pytest.mark.parametrize("text", MUST_NOT_TRIGGER)
def test_must_not_trigger(text):
    assert check_safety(text, HVAC) == []


@pytest.mark.parametrize("text", ACCEPTED_FALSE_ALARMS)
def test_accepted_false_alarms_still_trigger(text):
    assert check_safety(text, HVAC)


# --- Shape of a hit -----------------------------------------------------------


def test_hit_details():
    [hit] = check_safety("I smell gas in the kitchen", HVAC)
    assert hit.rule_set == "hvac_gas_co"
    assert hit.rule == "gas_smell"
    assert hit.hit_id == "hvac_gas_co:gas_smell"
    assert hit.matched_text == "smell gas"


def test_several_rules_can_fire():
    rules = {h.rule for h in check_safety("burning smell and sparks from the unit", HVAC)}
    assert rules == {"burning_smell", "electrical_sparks"}


def test_each_rule_reported_once():
    hits = check_safety("gas smell, I smell gas, smells like gas", HVAC)
    assert [h.rule for h in hits] == ["gas_smell"]


# --- Rule sets ----------------------------------------------------------------


def test_no_rule_sets_means_no_hits():
    assert check_safety("I smell gas", []) == []


def test_unknown_rule_set_is_an_error():
    with pytest.raises(ValueError, match="unknown safety rule set"):
        check_safety("I smell gas", ["plumbing_flood"])


def test_known_rule_sets_match_implemented_ones():
    assert KNOWN_RULE_SETS == frozenset(RULE_SETS)


# --- Whole email ----------------------------------------------------------------


def make_email(subject: str, body: str) -> EmailIn:
    return EmailIn.model_validate(
        {
            "tenant_id": "hvac_demo",
            "message_id": "<1@x>",
            "from": "a@example.com",
            "subject": subject,
            "body": body,
        }
    )


def test_subject_is_checked():
    assert check_email(make_email("GAS SMELL", "please call me"), HVAC)


def test_quoted_reply_history_is_checked():
    # Safety runs on the raw body, before the sanitizer strips quoted replies.
    body = "Any update?\n\n> On Mon, Jane wrote:\n> I smell gas near the furnace"
    assert check_email(make_email("Re: visit", body), HVAC)


def test_phrase_split_between_subject_and_body_triggers():
    # Subject "Smell" + body "of gas ..." is read as one text, so it still triggers.
    assert check_email(make_email("Smell", "of gas in the basement"), HVAC)
