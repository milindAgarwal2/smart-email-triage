"""One urgency definition for every prompt that assigns urgency (PLAN.md Q5, D50).

Calibration (D48) found the generator, which wrote the gold labels, and the
classifier used different definitions of `low` ("future planning" vs "nothing to
act on soon"). Both prompts now read URGENCY_GUIDE, so they cannot drift apart.
The judge's blind step reuses the classifier prompt, so it gets it too.
"""

import re
from pathlib import Path

import pytest

from triage import classifier, synth
from triage.schemas import URGENCY_GUIDE, Urgency
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


def clause(level: str) -> str:
    """The text of one level, e.g. everything after 'normal = ' up to the next level."""
    match = re.search(rf"\b{level} = (.*?)(?=; \w+ = |$)", URGENCY_GUIDE)
    assert match, f"no clause for {level}"
    return match.group(1)


# --- one definition, used everywhere ---------------------------------------------------


@pytest.mark.parametrize("few_shot", [False, True])
def test_classifier_prompt_uses_the_shared_guide(tax, few_shot):
    assert URGENCY_GUIDE in classifier.system_prompt(tax, few_shot=few_shot)


def test_generator_prompt_uses_the_shared_guide(tax):
    prompt = synth.system_prompt(tax)
    assert URGENCY_GUIDE in prompt
    assert "minimum urgency" in prompt  # the generator's own note on signals stays


def test_the_old_generator_definition_is_gone(tax):
    assert "future planning" not in synth.system_prompt(tax)


def test_the_guide_is_one_line(tax):
    # The classifier prompt has one "- urgency:" line; a newline would split it.
    assert "\n" not in URGENCY_GUIDE
    lines = [x for x in classifier.system_prompt(tax).splitlines() if x.startswith("- urgency:")]
    assert lines == [f"- urgency: {URGENCY_GUIDE}"]


# --- what the definition says ----------------------------------------------------------


def test_every_level_is_defined():
    for level in Urgency:
        assert clause(level.value)


def test_complaints_and_requests_with_a_date_are_normal():
    normal = clause("normal")
    for phrase in ("complaint", "quote", "visit", "account", "bill", "cancel"):
        assert phrase in normal, phrase


def test_low_is_only_for_nothing_to_act_on():
    low = clause("low")
    assert "nothing for us to act on" in low
    assert "praise" in low
    assert "planning" not in low  # a planned visit or quote is still a request


def test_information_only_questions_are_low_even_about_own_equipment():
    # Label review (D51): "what are these pipes outside?" and "is the old duct tape a
    # problem?" ask nothing of us beyond information, so they stay low.
    low = clause("low")
    assert "only ask for information" in low
    assert "even about their own equipment" in low
    assert "no visit" in low
    # Account, plan, order and bill questions stay normal.
    assert "own account, plan, order or bill" in clause("normal")


def test_an_active_water_leak_is_high():
    assert "an active water leak" in clause("high")


def test_unsure_between_normal_and_low_means_normal():
    assert URGENCY_GUIDE.endswith("When unsure between normal and low, choose normal.")


def test_critical_stays_reserved_for_danger_to_people():
    assert clause("critical").startswith("danger to people only")


def test_the_guide_names_no_tenant_labels(tax):
    # Hard rule #2: labels come from the taxonomy; the guide is shared by every tenant.
    for category_id in tax.category_ids:
        assert not re.search(rf"\b{re.escape(category_id)}\b", URGENCY_GUIDE), category_id
