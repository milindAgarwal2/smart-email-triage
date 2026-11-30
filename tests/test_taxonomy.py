"""Tests for triage/taxonomy.py (PLAN.md §4.1, §7.4).

Read these as the rules a taxonomy file must follow.
"""

import copy
from pathlib import Path

import pytest
import yaml

from triage.schemas import ClassifierOutput
from triage.taxonomy import (
    Taxonomy,
    TaxonomyError,
    UnknownLabelError,
    load_taxonomy,
    taxonomy_from_dict,
)

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"


def make_category(cat_id: str, **overrides) -> dict:
    cat = {
        "id": cat_id,
        "label": cat_id.replace("_", " ").title(),
        "description": f"Emails about {cat_id.replace('_', ' ')} for this test business.",
        "subtypes": ["a", "b"],
        "risk": "normal",
        "route": {"assign_to": "office", "sla_minutes": 60},
        "examples": [f"An example email about {cat_id}."],
    }
    cat.update(overrides)
    return cat


def minimal() -> dict:
    """Smallest valid taxonomy, for a made-up business (labels are not HVAC-specific)."""
    return {
        "tenant_id": "test_shop",
        "version": 1,
        "business": "Test Shop",
        "safety_rule_sets": [],
        "fallback": {
            "id": "needs_human",
            "label": "Needs Human Review",
            "route": {"assign_to": "reviewer", "sla_minutes": 60},
        },
        "categories": [make_category("orders"), make_category("returns")],
    }


def assert_invalid(data: dict, *fragments: str) -> None:
    with pytest.raises(TaxonomyError) as exc:
        taxonomy_from_dict(data)
    for fragment in fragments:
        assert fragment in str(exc.value)


# --- The real HVAC file ----------------------------------------------------


def test_hvac_taxonomy_loads():
    tax = load_taxonomy(HVAC_PATH)
    assert tax.tenant_id == "hvac_demo"
    assert tax.version == 1
    assert len(tax.categories) == 9
    assert tax.fallback.id == "needs_human"
    assert "hvac_gas_co" in tax.safety_rule_sets
    assert tax.get("safety_hazard").risk == "high"


def test_hvac_every_category_has_examples():
    tax = load_taxonomy(HVAC_PATH)
    for cat in tax.categories:
        assert cat.examples, f"{cat.id} has no examples"


# --- Valid custom taxonomy (proves labels are not hard-coded) ---------------


def test_minimal_custom_taxonomy_is_valid():
    tax = taxonomy_from_dict(minimal())
    assert tax.category_ids == ["orders", "returns"]
    assert tax.thresholds.judge_below_confidence == 0.75  # default


def test_category_enum_is_generated_from_yaml():
    enum = taxonomy_from_dict(minimal()).category_enum()
    assert [m.value for m in enum] == ["orders", "returns"]


# --- Validation rules: each should fail with a clear error ------------------


def test_duplicate_category_id():
    data = minimal()
    data["categories"].append(make_category("orders"))
    assert_invalid(data, "duplicate category id", "orders")


def test_description_too_short():
    data = minimal()
    data["categories"][0]["description"] = "Orders."
    assert_invalid(data, "categories.0.description")


def test_description_missing():
    data = minimal()
    del data["categories"][0]["description"]
    assert_invalid(data, "categories.0.description")


@pytest.mark.parametrize("bad_id", ["Orders", "1orders", "orders-new", "o", "x" * 42])
def test_bad_category_id_format(bad_id):
    data = minimal()
    data["categories"][0]["id"] = bad_id
    assert_invalid(data, "categories.0.id")


def test_unknown_risk():
    data = minimal()
    data["categories"][0]["risk"] = "extreme"
    assert_invalid(data, "categories.0.risk")


def test_unknown_safety_rule_set():
    data = minimal()
    data["safety_rule_sets"] = ["plumbing_flood"]
    assert_invalid(data, "unknown safety rule set", "plumbing_flood")


def test_too_many_categories():
    data = minimal()
    data["categories"] = [make_category(f"cat_{i}") for i in range(21)]
    assert_invalid(data, "categories")


def test_too_few_categories():
    data = minimal()
    data["categories"] = [make_category("orders")]
    assert_invalid(data, "categories")


def test_more_than_15_categories_warns():
    data = minimal()
    data["categories"] = [make_category(f"cat_{i}") for i in range(16)]
    with pytest.warns(UserWarning, match="16 categories"):
        taxonomy_from_dict(data)


def test_fallback_id_reused_as_category():
    data = minimal()
    data["categories"].append(make_category("needs_human"))
    assert_invalid(data, "fallback id", "needs_human")


def test_duplicate_subtype():
    data = minimal()
    data["categories"][0]["subtypes"] = ["late", "late"]
    assert_invalid(data, "duplicate subtype", "late")


def test_typo_in_field_name_is_rejected():
    data = minimal()
    data["categories"][0]["decription"] = data["categories"][0].pop("description")
    assert_invalid(data, "decription")


def test_threshold_out_of_range():
    data = minimal()
    data["thresholds"] = {"judge_below_confidence": 1.5}
    assert_invalid(data, "judge_below_confidence")


def test_safety_rule_sets_need_a_safety_category():
    data = minimal()
    data["safety_rule_sets"] = ["hvac_gas_co"]
    assert_invalid(data, "safety_category must name")


def test_safety_category_must_exist():
    data = minimal()
    data["safety_rule_sets"] = ["hvac_gas_co"]
    data["safety_category"] = "safety_hazard"
    assert_invalid(data, "safety_hazard", "must be one of the categories")


def test_no_safety_rules_needs_no_safety_category():
    assert taxonomy_from_dict(minimal()).safety_category is None


def test_safety_category_can_be_renamed():
    data = minimal()
    data["safety_rule_sets"] = ["hvac_gas_co"]
    data["safety_category"] = "danger"
    data["categories"].append(make_category("danger", risk="high"))
    assert taxonomy_from_dict(data).safety_category == "danger"


def test_safety_category_must_be_high_risk():
    data = minimal()
    data["safety_rule_sets"] = ["hvac_gas_co"]
    data["safety_category"] = "safety_hazard"
    data["categories"].append(make_category("safety_hazard", risk="normal"))
    assert_invalid(data, "safety_hazard", "risk: high")


# --- Loading files -----------------------------------------------------------


def test_missing_file(tmp_path):
    with pytest.raises(TaxonomyError, match="not found"):
        load_taxonomy(tmp_path / "nope.yaml")


def test_invalid_yaml_syntax(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("categories: [unclosed\n")
    with pytest.raises(TaxonomyError, match="broken.yaml"):
        load_taxonomy(path)


def test_top_level_must_be_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(TaxonomyError, match="mapping"):
        load_taxonomy(path)


def test_error_message_names_the_file(tmp_path):
    data = minimal()
    data["categories"][0]["risk"] = "extreme"
    path = tmp_path / "shop.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(TaxonomyError, match="shop.yaml"):
        load_taxonomy(path)


# --- Checking classifier output against the taxonomy ------------------------


@pytest.fixture
def tax() -> Taxonomy:
    return load_taxonomy(HVAC_PATH)


def classifier_output(**overrides) -> ClassifierOutput:
    data = {
        "category": "emergency",
        "subtype": "no_heat",
        "urgency": "high",
        "sentiment": "negative",
        "confidence": 0.9,
    }
    data.update(overrides)
    return ClassifierOutput.model_validate(data)


def test_known_label_passes(tax):
    out = tax.check_classifier_output(classifier_output())
    assert out.category == "emergency"
    assert out.subtype == "no_heat"


def test_unknown_label_raises(tax):
    with pytest.raises(UnknownLabelError, match="made_up"):
        tax.check_classifier_output(classifier_output(category="made_up"))


def test_llm_cannot_choose_fallback(tax):
    # needs_human is decided by our code, never picked by the LLM.
    with pytest.raises(UnknownLabelError):
        tax.check_classifier_output(classifier_output(category="needs_human", subtype=None))


def test_subtype_from_other_category_becomes_none(tax):
    out = tax.check_classifier_output(classifier_output(subtype="invoice"))
    assert out.subtype is None


def test_unknown_secondary_categories_are_dropped(tax):
    out = tax.check_classifier_output(
        classifier_output(secondary_categories=["billing", "made_up", "emergency", "billing"])
    )
    # unknown dropped, primary dropped, duplicates removed
    assert out.secondary_categories == ["billing"]


def test_check_does_not_modify_input(tax):
    original = classifier_output(subtype="invoice")
    tax.check_classifier_output(original)
    assert original.subtype == "invoice"


# --- Prompt text --------------------------------------------------------------


def test_prompt_block_lists_every_category(tax):
    text = tax.prompt_block()
    for cat in tax.categories:
        assert cat.id in text
        assert cat.label in text
        assert cat.examples[0] in text
    assert "needs_human" not in text  # the LLM is not offered the fallback


def test_prompt_block_is_deterministic(tax):
    assert tax.prompt_block() == copy.deepcopy(tax).prompt_block()


# --- Signals (cross-cutting flags such as churn_risk) ------------------------------


def make_signal(sig_id: str = "churn_risk", **overrides) -> dict:
    sig = {
        "id": sig_id,
        "label": "Churn risk",
        "description": "Customer threatens to leave or switch to a competitor.",
        "notify": ["manager_slack"],
        "min_urgency": "high",
    }
    sig.update(overrides)
    return sig


def test_hvac_has_churn_risk_signal():
    tax = load_taxonomy(HVAC_PATH)
    sig = tax.get_signal("churn_risk")
    assert sig is not None
    assert sig.min_urgency == "high"
    assert "manager_slack" in sig.notify


def test_signals_are_optional():
    tax = taxonomy_from_dict(minimal())
    assert tax.signal_ids == []
    assert tax.signals_prompt_block() == ""


def test_duplicate_signal_id():
    data = minimal()
    data["signals"] = [make_signal(), make_signal()]
    assert_invalid(data, "duplicate signal id")


def test_signal_id_cannot_reuse_category_id():
    data = minimal()
    data["signals"] = [make_signal("orders")]
    assert_invalid(data, "already used as a category id")


def test_signal_unknown_min_urgency():
    data = minimal()
    data["signals"] = [make_signal(min_urgency="asap")]
    assert_invalid(data, "signals.0.min_urgency")


def test_signals_prompt_block_lists_signals():
    data = minimal()
    data["signals"] = [make_signal(examples=["I'm switching companies."])]
    text = taxonomy_from_dict(data).signals_prompt_block()
    assert "churn_risk" in text and "I'm switching companies." in text


# --- v0.2: signals in classifier output, examples on/off ----------------------


def test_unknown_signals_are_dropped_not_rejected(tax):
    # D32: a bad signal id is dropped; it never sends the email to a human.
    out = tax.check_classifier_output(
        classifier_output(
            signals=[
                {"id": "churn_risk", "evidence": "I'm calling someone else"},
                {"id": "made_up", "evidence": "x"},
                {"id": "churn_risk", "evidence": "duplicate"},
            ]
        )
    )
    assert [s.id for s in out.signals] == ["churn_risk"]
    assert out.signals[0].evidence == "I'm calling someone else"


def test_prompt_block_without_examples(tax):
    # Zero-shot vs few-shot (v0.2 eval): examples can be left out of the prompt.
    text = tax.prompt_block(examples=False)
    assert "Example:" not in text
    for cat in tax.categories:
        assert cat.id in text
    assert "Example:" not in tax.signals_prompt_block(examples=False)
    assert "Example:" in tax.signals_prompt_block()


# --- v0.2: urgency floor config (F-11) and the critical cap (D27) -----------------


def test_hvac_urgency_floor():
    floor = load_taxonomy(HVAC_PATH).urgency_floor
    assert floor.min_urgency == "high"
    assert floor.system_down == {"emergency": ["no_heat", "no_cooling"]}


def test_urgency_floor_is_optional():
    assert taxonomy_from_dict(minimal()).urgency_floor is None


def test_urgency_floor_unknown_category():
    data = minimal()
    data["urgency_floor"] = {"system_down": {"made_up": []}}
    assert_invalid(data, "urgency_floor", "made_up")


def test_urgency_floor_unknown_subtype():
    data = minimal()
    data["urgency_floor"] = {"system_down": {"orders": ["zzz"]}}
    assert_invalid(data, "urgency_floor", "zzz")


def test_urgency_floor_cannot_be_critical():
    data = minimal()
    data["urgency_floor"] = {"min_urgency": "critical", "system_down": {"orders": []}}
    assert_invalid(data, "critical")


def test_signal_min_urgency_cannot_be_critical():
    data = minimal()
    data["signals"] = [make_signal(min_urgency="critical")]
    assert_invalid(data, "critical")


def test_hvac_churn_risk_caps_sla():
    assert load_taxonomy(HVAC_PATH).get_signal("churn_risk").max_sla_minutes == 60


def test_signal_max_sla_cannot_be_negative():
    data = minimal()
    data["signals"] = [make_signal(max_sla_minutes=-5)]
    assert_invalid(data, "max_sla_minutes")


# --- Keywords for rules-only mode (F-20, D37) ----------------------------------------


def test_keywords_are_optional_and_normalized():
    data = minimal()
    data["categories"][0]["keywords"] = ["  Order   NUMBER ", "tracking"]
    tax = taxonomy_from_dict(data)
    assert tax.get("orders").keywords == ["order number", "tracking"]
    assert tax.get("returns").keywords == []


def test_blank_keyword_is_invalid():
    data = minimal()
    data["categories"][0]["keywords"] = ["   "]
    assert_invalid(data, "blank")


def test_duplicate_keyword_in_one_category_is_invalid():
    data = minimal()
    data["categories"][0]["keywords"] = ["tracking", "Tracking"]
    assert_invalid(data, "duplicate keyword", "tracking")


def test_same_keyword_in_two_categories_is_invalid():
    # It would always match both, so it could never decide anything.
    data = minimal()
    data["categories"][0]["keywords"] = ["refund"]
    data["categories"][1]["keywords"] = ["REFUND"]
    assert_invalid(data, "refund", "orders", "returns")


def test_hvac_safety_category_has_no_keywords():
    # Safety is decided by the rules in code (hard rule #1), never by keywords.
    tax = load_taxonomy(HVAC_PATH)
    assert tax.get(tax.safety_category).keywords == []
