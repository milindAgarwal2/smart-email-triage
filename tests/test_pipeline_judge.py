"""The judge inside the pipeline (PLAN.md §4.4, F-07, F-08, F-09, D46).

FakeProvider only: no API key, no cost (hard rule #9). One FakeProvider plays
both models; its script lists the classifier's answer first, then the judge's.
"""

from pathlib import Path

import pytest

from triage.pipeline import judge_triggers, run_pipeline
from triage.providers import FakeProvider, ProviderError
from triage.schemas import ClassifierOutput, DecidedBy, EmailIn, Urgency, Verdict
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"
MODEL, JUDGE = "test-classifier", "test-judge"
RATTLE = "The furnace makes a rattling noise when it starts. Can someone look at it this week?"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


def email(body=RATTLE, subject="Furnace noise") -> EmailIn:
    return EmailIn.model_validate(
        {
            "tenant_id": "hvac_demo",
            "message_id": "msg-1",
            "from": "pat@example.com",
            "subject": subject,
            "body": body,
        }
    )


def answer(**overrides) -> dict:
    data = {
        "category": "repair",
        "subtype": None,
        "secondary_categories": [],
        "urgency": "normal",
        "sentiment": "neutral",
        "confidence": 0.9,
        "reason": "Equipment problem.",
        "evidence": "rattling noise",
        "extracted": {},
        "signals": [],
        "injection_suspected": False,
    }
    data.update(overrides)
    return data


def critique(**overrides) -> dict:
    data = {
        "judge_category": "repair",
        "judge_urgency": "normal",
        "verdict": "agree",
        "error_type": "none",
        "evidence": "rattling noise",
        "explanation": "A noise, not an outage.",
    }
    data.update(overrides)
    return data


def run(tax, script, body=RATTLE, judge_model=JUDGE):
    fake = FakeProvider(script)
    d = run_pipeline(email(body), tax, fake, MODEL, judge_model=judge_model)
    return d, fake


# --- when the judge runs (F-08) ------------------------------------------------------


def test_triggers(tax):
    out = ClassifierOutput.model_validate
    assert judge_triggers(out(answer()), tax) == []
    assert judge_triggers(out(answer(category="emergency", subtype="no_heat")), tax) == [
        "high-risk category emergency"
    ]
    assert judge_triggers(out(answer(confidence=0.5)), tax) == ["confidence 0.50 < 0.80"]
    assert judge_triggers(out(answer(injection_suspected=True)), tax) == ["injection suspected"]


def test_hvac_threshold_catches_round_number_confidence(tax):
    # Models give round numbers; 0.75 was not < 0.75, so a real category error slipped
    # past (calibration case hvac-h025). HVAC judges below 0.8 (D48).
    out = ClassifierOutput.model_validate
    assert tax.thresholds.judge_below_confidence == 0.8
    assert judge_triggers(out(answer(confidence=0.75)), tax) == ["confidence 0.75 < 0.80"]
    assert judge_triggers(out(answer(confidence=0.8)), tax) == []


def test_no_judge_model_means_no_judge(tax):
    d, fake = run(tax, [answer(category="emergency", subtype="no_heat")], judge_model=None)
    assert len(fake.calls) == 1
    assert d.judge.ran is False and d.decided_by == DecidedBy.CLASSIFIER


def test_confident_low_risk_answer_is_not_judged(tax):
    d, fake = run(tax, [answer()])
    assert len(fake.calls) == 1 and d.judge.ran is False
    assert d.models.judge is None


def test_safety_rule_decisions_are_never_judged(tax):
    d, fake = run(tax, [], body="I smell gas near the furnace.")
    assert d.decided_by == DecidedBy.SAFETY_RULE
    assert fake.calls == [] and d.judge.ran is False


def test_rules_only_has_no_judge(tax):
    with pytest.raises(ValueError, match="rules-only"):
        run_pipeline(email(), tax, None, None, judge_model=JUDGE)


# --- agree -----------------------------------------------------------------------------


def test_agree_keeps_the_classifier_answer(tax):
    d, fake = run(tax, [answer(confidence=0.5), answer()])  # blind step matches
    assert [c.model for c in fake.calls] == [MODEL, JUDGE]
    assert d.decided_by == DecidedBy.CLASSIFIER_JUDGE
    assert not d.needs_human and d.error is None
    assert d.category == "repair" and d.route.assign_to == "dispatch"
    assert d.judge.ran and d.judge.verdict == Verdict.AGREE
    assert d.judge.triggers == ["confidence 0.50 < 0.80"]
    assert d.models.classifier == MODEL and d.models.judge == JUDGE
    assert d.cost_usd == 0.0  # FakeProvider costs 0; both calls were added


# --- disagree / unsure / failure -> needs_human with the most urgent route (D46) ------


def test_judge_finds_an_emergency_the_route_is_not_delayed(tax):
    blind = answer(category="emergency", subtype="no_heat", urgency="high")
    d, _ = run(
        tax,
        [
            answer(confidence=0.5),
            blind,
            critique(verdict="disagree", judge_category="emergency", judge_urgency="high"),
        ],
    )
    assert d.needs_human
    assert d.candidates[:2] == ["repair", "emergency"]
    # emergency (15 min) beats repair (240 min)
    assert d.category == "emergency" and d.route.sla_minutes == 15
    assert d.subtype == "no_heat" and d.urgency == Urgency.HIGH
    assert d.judge.verdict == Verdict.DISAGREE
    assert d.error and "disagree" in d.error


def test_judge_doubts_an_emergency_it_stays_on_the_fast_route(tax):
    d, _ = run(
        tax,
        [
            answer(category="emergency", subtype="no_heat", urgency="high"),
            answer(),
            critique(verdict="disagree", judge_category="repair"),
        ],
    )
    assert d.needs_human
    assert d.category == "emergency" and d.route.sla_minutes == 15
    assert d.candidates[:2] == ["emergency", "repair"]
    assert d.urgency == Urgency.HIGH


def test_unsure_is_needs_human(tax):
    d, _ = run(tax, [answer(confidence=0.5), answer(urgency="low"), critique(verdict="unsure")])
    assert d.needs_human and d.judge.verdict == Verdict.UNSURE
    assert d.category == "repair"  # only one category among the candidates


def test_judge_failure_is_needs_human_on_the_classifier_route(tax):
    d, _ = run(tax, [answer(confidence=0.5), ProviderError("overloaded")])
    assert d.needs_human and d.judge.ran and d.judge.verdict is None
    assert d.category == "repair" and d.route.sla_minutes == 240
    assert d.error and "overloaded" in d.error
    assert d.models.judge == JUDGE


def test_judge_seeing_danger_routes_to_safety(tax):
    # Hard rule #1: the judge's blind answer is safety; the critique's "agree" is not trusted.
    d, _ = run(
        tax,
        [
            answer(confidence=0.5),
            answer(category="safety_hazard", subtype="burning_smell", urgency="critical"),
            critique(verdict="agree"),
        ],
        body="There is an odd smell from the vents when the furnace runs.",
    )
    assert d.needs_human and d.judge.verdict == Verdict.UNSURE
    assert d.category == "safety_hazard" and d.urgency == Urgency.CRITICAL
    assert d.route.assign_to == "oncall"


def test_critical_stays_reserved_for_safety(tax):
    # The judge says critical for an emergency: the decision caps it at high (D27).
    d, _ = run(
        tax,
        [
            answer(confidence=0.5),
            answer(category="emergency", subtype="no_heat", urgency="critical"),
            critique(verdict="disagree", judge_category="emergency", judge_urgency="critical"),
        ],
    )
    assert d.category == "emergency" and d.urgency == Urgency.HIGH


def test_judge_raising_urgency_on_the_same_category_is_kept(tax):
    # Same category, judge says more urgent: no route switch, but the higher urgency stays (D46).
    d, _ = run(
        tax,
        [
            answer(confidence=0.5),
            answer(urgency="high"),
            critique(verdict="disagree", judge_urgency="high", error_type="missed_urgency"),
        ],
    )
    assert d.needs_human and d.candidates[0] == "repair"
    assert d.category == "repair" and d.route.sla_minutes == 240
    assert d.urgency == Urgency.HIGH


def test_judge_saying_critical_on_the_same_category_is_capped(tax):
    # Same category, judge says critical: capped at high outside safety (D27).
    d, _ = run(
        tax,
        [
            answer(confidence=0.5),
            answer(urgency="critical"),
            critique(verdict="disagree", judge_urgency="critical", error_type="missed_urgency"),
        ],
    )
    assert d.category == "repair" and d.urgency == Urgency.HIGH


def test_signals_still_apply_after_the_judge(tax):
    churn = [{"id": "churn_risk", "evidence": "thinking of switching"}]
    d, _ = run(
        tax,
        [
            answer(category="billing", subtype=None, confidence=0.5, signals=churn),
            answer(category="billing", subtype=None, urgency="low"),
            critique(verdict="unsure", judge_category="billing"),
        ],
        body="Your invoice is wrong again, I'm thinking of switching companies.",
    )
    assert d.needs_human and d.category == "billing"
    assert d.route.sla_minutes == 60  # churn_risk caps billing's 1440 (D36)
    assert d.route.notify  # the signal's notify targets are kept
