"""Tests for triage/synth.py with FakeProvider (no API key, no cost)."""

from pathlib import Path

import pytest

from triage.dataset import REQUIRED_TAGS, DatasetEmail, label_problems
from triage.providers import FakeProvider, ProviderError
from triage.synth import (
    BATCH_SIZE,
    EmailSpec,
    Plan,
    estimate,
    generate,
    merge,
    output_schema,
    plan_specs,
    sender_address,
    system_prompt,
    user_prompt,
)
from triage.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
HVAC = load_taxonomy(ROOT / "taxonomies" / "hvac.yaml")


def llm_email(**overrides) -> dict:
    """One email as the LLM returns it (before we add id/from/split/source)."""
    data = {
        "subject": "No heat",
        "body": "Furnace stopped working last night, it's freezing.",
        "sender_name": "Maria Lopez",
        "gold_category": "emergency",
        "gold_subtype": "no_heat",
        "gold_urgency": "high",
        "gold_secondary": [],
        "gold_signals": [],
        "tags": ["seasonal"],
        "note": "System down in cold weather.",
    }
    data.update(overrides)
    return data


def existing_email(**overrides) -> DatasetEmail:
    data = {
        "id": "hvac-h001",
        "subject": "s",
        "body": "an existing email body",
        "from": "a@example.com",
        "gold_category": "repair",
        "gold_subtype": "noise",
        "gold_urgency": "normal",
        "split": "eval",
        "source": "hand",
    }
    data.update(overrides)
    return DatasetEmail.model_validate(data)


# --- Planning -----------------------------------------------------------------------


def test_plan_fills_only_the_gaps():
    plan = plan_specs([existing_email()], HVAC, per_category=2, per_tag=0, per_signal=0)
    cats = [s.category for s in plan.specs]
    assert cats.count("repair") == 1  # 1 already exists
    assert cats.count("billing") == 2
    assert len(plan.specs) == 2 * 9 - 1


def test_plan_includes_tags_and_signals():
    plan = plan_specs([], HVAC, per_category=0, per_tag=1, per_signal=2)
    assert {s.tag for s in plan.specs if s.tag} == set(REQUIRED_TAGS)
    assert [s.signal for s in plan.specs if s.signal] == ["churn_risk", "churn_risk"]


def test_plan_is_deterministic_and_batched():
    a = plan_specs([], HVAC, per_category=3, seed=1)
    b = plan_specs([], HVAC, per_category=3, seed=1)
    assert a.specs == b.specs
    assert all(len(job) <= BATCH_SIZE for job in a.jobs)


# --- Prompt and schema come from the taxonomy -----------------------------------------


def test_schema_enums_come_from_taxonomy():
    email = output_schema(HVAC)["properties"]["emails"]["items"]["properties"]
    assert email["gold_category"]["enum"] == HVAC.category_ids
    assert "needs_human" not in email["gold_category"]["enum"]
    assert email["gold_signals"]["items"]["enum"] == ["churn_risk"]


def test_prompts_mention_categories_and_requirements():
    assert "safety_hazard" in system_prompt(HVAC)
    assert "churn_risk" in system_prompt(HVAC)
    text = user_prompt([EmailSpec(category="billing"), EmailSpec(tag="typos")])
    assert "gold_category must be 'billing'" in text
    assert "must have tag 'typos'" in text


# --- Generating ---------------------------------------------------------------------------


def run(responses, specs, existing=()):
    fake = FakeProvider(list(responses))
    result = generate(Plan(list(specs)), HVAC, fake, "fake-model", list(existing))
    return result, fake


def test_valid_emails_become_candidates():
    result, fake = run(
        [{"emails": [llm_email(), llm_email(body="AC is out and it's 100 degrees.")]}],
        [EmailSpec(category="emergency"), EmailSpec(tag="seasonal")],
    )
    assert [c.id for c in result.candidates] == ["cand-0001", "cand-0002"]
    c = result.candidates[0]
    assert c.sender == "maria.lopez@example.com"
    assert c.source == "synthetic" and c.split == "eval"
    assert label_problems(result.candidates, HVAC) == []
    assert result.rejected == []
    assert fake.calls[0].effort == "medium"


@pytest.mark.parametrize(
    ("spec", "email", "reason"),
    [
        (EmailSpec(category="billing"), llm_email(), "asked for category 'billing'"),
        (EmailSpec(tag="typos"), llm_email(), "asked for tag 'typos'"),
        (EmailSpec(signal="churn_risk"), llm_email(), "asked for signal 'churn_risk'"),
        (EmailSpec(), llm_email(gold_subtype="invoice"), "not in 'emergency'"),
        (
            EmailSpec(),
            llm_email(gold_category="safety_hazard", gold_subtype="gas_smell"),
            "critical",
        ),
        (EmailSpec(), llm_email(gold_signals=["churn_risk"], gold_urgency="low"), ">= high"),
        (EmailSpec(), llm_email(gold_urgency="whenever"), "invalid"),
    ],
)
def test_bad_emails_are_rejected(spec, email, reason):
    result, _ = run([{"emails": [email]}], [spec])
    assert result.candidates == []
    assert reason in result.rejected[0]


def test_duplicate_of_existing_body_is_rejected():
    result, _ = run(
        [{"emails": [llm_email(body="An existing  EMAIL body")]}],
        [EmailSpec()],
        existing=[existing_email()],
    )
    assert result.rejected == ["cand-0001: duplicate body"]


def test_provider_error_skips_the_batch_and_continues():
    specs = [EmailSpec()] * (BATCH_SIZE + 1)
    result, _ = run(
        [ProviderError("refused"), {"emails": [llm_email()]}],
        specs,
    )
    assert "batch 1: refused" in result.rejected[0]
    assert len(result.candidates) == 1


def test_wrong_number_of_emails_is_reported():
    result, _ = run([{"emails": [llm_email()]}], [EmailSpec(), EmailSpec()])
    assert "asked for 2, got 1" in result.rejected[0]
    assert len(result.candidates) == 1


def test_usage_is_added_up():
    result, _ = run([{"emails": [llm_email()]}], [EmailSpec()])
    assert result.input_tokens == 10 and result.output_tokens == 20


# --- Helpers, estimate, merge ----------------------------------------------------------------


def test_sender_addresses_are_example_com_and_unique():
    taken: set[str] = set()
    assert sender_address("Maria López", taken) == "maria.l.pez@example.com"
    assert sender_address("Maria López", taken) == "maria.l.pez2@example.com"
    assert sender_address("", taken) == "customer@example.com"


def test_estimate_has_a_cost_for_known_models():
    plan = plan_specs([], HVAC, per_category=1, per_tag=0, per_signal=0)
    tokens_in, tokens_out, cost = estimate(plan, HVAC, "claude-opus-5-5")
    assert tokens_in > 0 and tokens_out > 0 and cost > 0
    assert estimate(plan, HVAC, "unknown-model")[2] is None


def test_merge_assigns_final_ids_and_splits():
    result, _ = run(
        [{"emails": [llm_email(body=f"email number {i}") for i in range(5)]}],
        [EmailSpec()] * 5,
    )
    merged = merge(
        result.candidates,
        [existing_email(), existing_email(id="hvac-s007", body="older synthetic")],
        id_prefix="hvac",
        exclude={"cand-0002"},
    )
    new = merged[2:]
    assert [e.id for e in new] == ["hvac-s008", "hvac-s009", "hvac-s010", "hvac-s011"]
    assert all(e.split in ("eval", "seed") for e in new)
    # deterministic: merging again gives the same splits
    again = merge(result.candidates, merged[:2], id_prefix="hvac", exclude={"cand-0002"})
    assert [e.split for e in again[2:]] == [e.split for e in new]


# --- Variety: avoid repeating names and scenarios --------------------------------------


def test_used_names_come_from_sender_addresses():
    from triage.synth import used_names

    emails = [
        existing_email(**{"from": "rosa.delgado@example.com"}),
        existing_email(id="x2", **{"from": "rosa.delgado2@example.com"}),
        existing_email(id="x3", **{"from": "growth@example.org"}),
    ]
    first, last = used_names(emails)
    assert first == ["Growth", "Rosa"]
    assert last == ["Delgado"]


def test_user_prompt_lists_names_and_subjects_to_avoid():
    text = user_prompt(
        [EmailSpec(category="billing")],
        avoid_surnames=["Delgado", "Okafor"],
        covered_subjects=["Charged twice AGAIN"],
    )
    assert "Delgado, Okafor" in text
    assert "Charged twice AGAIN" in text


def test_later_batches_avoid_names_from_earlier_batches():
    specs = [EmailSpec(category="emergency")] * (BATCH_SIZE + 1)
    first_batch = [
        llm_email(body=f"body {i}", sender_name="Walt Kowalczyk") for i in range(BATCH_SIZE)
    ]
    result, fake = run(
        [{"emails": first_batch}, {"emails": [llm_email(body="last one")]}],
        specs,
    )
    assert "Kowalczyk" not in fake.calls[0].user
    assert "Kowalczyk" in fake.calls[1].user
    # subjects already written in this run are listed too
    assert "No heat" in fake.calls[1].user
