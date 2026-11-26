"""Tests for triage/schemas.py. Examples mirror PLAN.md §4.2-4.5."""

import pytest
from pydantic import ValidationError

from triage.schemas import (
    MAX_RAW_BODY_CHARS,
    ClassifierOutput,
    DecidedBy,
    Decision,
    EmailIn,
    JudgeResult,
    Urgency,
    Verdict,
)

# --- EmailIn ---------------------------------------------------------------

EMAIL_JSON = {
    "tenant_id": "hvac_demo",
    "message_id": "<abc@mail>",
    "from": "jane.doe@example.com",
    "subject": "No heat!!",
    "body": "Furnace quit last night...",
    "received_at": "2026-11-25T08:15:00Z",
    "has_attachments": False,
}


def test_email_in_reads_from_alias():
    email = EmailIn.model_validate(EMAIL_JSON)
    assert email.sender == "jane.doe@example.com"
    # Serializing with by_alias gives back the "from" key.
    assert email.model_dump(by_alias=True)["from"] == "jane.doe@example.com"


def test_email_in_ignores_unknown_fields_from_upstream():
    email = EmailIn.model_validate({**EMAIL_JSON, "n8n_execution_id": "123"})
    assert not hasattr(email, "n8n_execution_id")


def test_email_in_requires_message_id():
    data = {k: v for k, v in EMAIL_JSON.items() if k != "message_id"}
    with pytest.raises(ValidationError):
        EmailIn.model_validate(data)


def test_email_in_rejects_huge_body():
    with pytest.raises(ValidationError):
        EmailIn.model_validate({**EMAIL_JSON, "body": "x" * (MAX_RAW_BODY_CHARS + 1)})


# --- ClassifierOutput ------------------------------------------------------

CLASSIFIER_JSON = {
    "category": "emergency",
    "subtype": "no_heat",
    "secondary_categories": [],
    "urgency": "high",
    "sentiment": "negative",
    "confidence": 0.91,
    "reason": "Customer reports furnace not working overnight in freezing weather.",
    "evidence": "Furnace quit last night, it's 15 degrees",
    "extracted": {
        "address": None,
        "equipment": "furnace",
        "brand": None,
        "symptom": "not working",
        "vulnerable_occupant": True,
        "customer_reference": None,
    },
    "injection_suspected": False,
}


def test_classifier_output_valid_example():
    out = ClassifierOutput.model_validate(CLASSIFIER_JSON)
    assert out.urgency is Urgency.HIGH
    assert out.extracted.equipment == "furnace"
    assert out.extracted.callback_phone is None  # omitted fields default to None


@pytest.mark.parametrize("confidence", [-0.1, 1.5])
def test_classifier_confidence_out_of_range(confidence):
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate({**CLASSIFIER_JSON, "confidence": confidence})


def test_classifier_unknown_urgency():
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate({**CLASSIFIER_JSON, "urgency": "super-urgent"})


def test_classifier_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate({**CLASSIFIER_JSON, "assign_to": "ceo"})


def test_classifier_rejects_extra_extracted_fields():
    bad = {**CLASSIFIER_JSON, "extracted": {"equipment": "furnace", "credit_card": "1234"}}
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate(bad)


def test_classifier_any_category_string_allowed_here():
    # Category ids are checked against the taxonomy later, not by the schema.
    out = ClassifierOutput.model_validate({**CLASSIFIER_JSON, "category": "made_up"})
    assert out.category == "made_up"


# --- JudgeResult -----------------------------------------------------------

JUDGE_JSON = {
    "judge_category": "safety_hazard",
    "verdict": "disagree",
    "error_type": "missed_safety",
    "evidence": "a weird burning smell when it starts",
    "explanation": "Burning smell indicates a potential hazard, not a routine repair.",
}


def test_judge_result_valid_example():
    res = JudgeResult.model_validate(JUDGE_JSON)
    assert res.verdict is Verdict.DISAGREE


def test_judge_result_unknown_verdict():
    with pytest.raises(ValidationError):
        JudgeResult.model_validate({**JUDGE_JSON, "verdict": "maybe"})


# --- Decision --------------------------------------------------------------

DECISION_JSON = {
    "decision_id": "dec_01H",
    "tenant_id": "hvac_demo",
    "taxonomy_version": 1,
    "category": "emergency",
    "label": "Emergency",
    "subtype": "no_heat",
    "secondary_categories": [],
    "urgency": "high",
    "sentiment": "negative",
    "needs_human": False,
    "candidates": ["emergency"],
    "decided_by": "classifier+judge",
    "safety_rule_hit": None,
    "route": {"assign_to": "dispatch", "sla_minutes": 15, "notify": ["dispatch_slack"]},
    "extracted": {"equipment": "furnace", "vulnerable_occupant": True},
    "judge": {"ran": True, "verdict": "agree"},
    "models": {"classifier": "model-a", "judge": "model-b"},
    "latency_ms": 2140,
    "cost_usd": 0.0031,
}


def test_decision_valid_example():
    d = Decision.model_validate(DECISION_JSON)
    assert d.decided_by is DecidedBy.CLASSIFIER_JUDGE
    assert d.route.sla_minutes == 15


def test_decision_requires_taxonomy_version():
    data = {k: v for k, v in DECISION_JSON.items() if k != "taxonomy_version"}
    with pytest.raises(ValidationError):
        Decision.model_validate(data)


SAFETY_DECISION = {
    **DECISION_JSON,
    "category": "safety_hazard",
    "label": "Safety Hazard",
    "subtype": "gas_smell",
    "urgency": "critical",
    "sentiment": None,
    "decided_by": "safety_rule",
    "safety_rule_hit": "hvac_gas_co:gas_smell",
    "judge": {"ran": False},
}


def test_safety_decision_valid():
    d = Decision.model_validate(SAFETY_DECISION)
    assert d.sentiment is None


def test_safety_decision_needs_rule_name():
    with pytest.raises(ValidationError, match="safety_rule_hit"):
        Decision.model_validate({**SAFETY_DECISION, "safety_rule_hit": None})


def test_safety_decision_must_be_critical():
    with pytest.raises(ValidationError, match="critical"):
        Decision.model_validate({**SAFETY_DECISION, "urgency": "high"})
