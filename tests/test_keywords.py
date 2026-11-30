"""Tests for triage/keywords.py: rules-only mode, no API key (F-20, D37).

    result = keyword_classify(email, taxonomy)
    result.category    # set only when exactly one category matched
    result.matches     # {category id: [keywords found]}, in taxonomy order
    result.candidates  # the matched category ids
    result.error       # why it needs a human; None when it decided

Keywords come from the taxonomy YAML (hard rule #2). Matching is whole-word
and ignores case. It runs on the cleaned text (quoted replies removed), the
same text the classifier sees.
"""

from pathlib import Path

import pytest

from triage.keywords import find_matches, keyword_classify
from triage.schemas import EmailIn
from triage.taxonomy import load_taxonomy, taxonomy_from_dict

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


def email(subject="Hello", body="Hi there.", tenant_id="hvac_demo") -> EmailIn:
    return EmailIn.model_validate(
        {
            "tenant_id": tenant_id,
            "message_id": "msg-1",
            "from": "pat@example.com",
            "subject": subject,
            "body": body,
        }
    )


# --- Matching --------------------------------------------------------------------


def test_one_category_matches_and_decides(tax):
    r = keyword_classify(email("Invoice question", "Can you resend invoice 4471?"), tax)
    assert r.category == "billing"
    assert r.matches == {"billing": ["invoice"]}
    assert r.candidates == ["billing"]
    assert r.error is None


def test_no_match_needs_a_human(tax):
    r = keyword_classify(email("Quick question", "Are you open on Saturdays?"), tax)
    assert r.category is None
    assert r.candidates == []
    assert "no keyword" in r.error


def test_several_categories_need_a_human(tax):
    # "reschedule" (scheduling) and "tune-up" (maintenance): a person decides.
    r = keyword_classify(email("Tune-up", "Can I reschedule my tune-up to Friday?"), tax)
    assert r.category is None
    assert r.candidates == ["maintenance", "scheduling"]  # taxonomy order
    assert "maintenance" in r.error and "scheduling" in r.error


def test_several_keywords_of_one_category_still_decide(tax):
    r = keyword_classify(email("Help", "I was charged twice, please refund the payment."), tax)
    assert r.category == "billing"
    assert r.matches["billing"] == ["charged", "payment", "refund"]  # YAML order


def test_subject_counts(tax):
    r = keyword_classify(email("Need a quote", "Thanks!"), tax)
    assert r.category == "install_quote"


# --- Whole words, any case ----------------------------------------------------


def test_matching_ignores_case(tax):
    assert keyword_classify(email("WARRANTY", "Is it covered?"), tax).category == "warranty_plans"


@pytest.mark.parametrize(
    "text",
    [
        "The billboard on Main St has your logo.",  # "bill" inside "billboard"
        "There's no action needed on our side.",  # "no ac" inside "no action"
        "The metal panel came loose.",  # "eta" inside "metal"
        "We reviewed it already.",  # "review" inside "reviewed"
    ],
)
def test_keywords_match_whole_words_only(tax, text):
    assert find_matches(text, tax) == {}


def test_phrase_matches_across_extra_spaces_and_newlines(tax):
    assert find_matches("We have no\n  heat since last night.", tax) == {"emergency": ["no heat"]}


def test_keyword_next_to_punctuation_matches(tax):
    assert find_matches("Billing: (invoice #12), help!", tax) == {"billing": ["invoice", "billing"]}


# --- Cleaned text only ----------------------------------------------------------


def test_quoted_reply_does_not_count(tax):
    body = "Thanks, see you then.\n\nOn Mon, Acme wrote:\n> Your invoice is attached."
    r = keyword_classify(email("Re: visit", body), tax)
    assert r.category is None
    assert r.candidates == []


# --- Labels come from the taxonomy (hard rule #2) ----------------------------------


def test_works_with_any_taxonomy():
    data = {
        "tenant_id": "test_shop",
        "version": 1,
        "business": "Test Shop",
        "safety_rule_sets": [],
        "fallback": {
            "id": "needs_human",
            "label": "Needs Human Review",
            "route": {"assign_to": "reviewer", "sla_minutes": 60},
        },
        "categories": [
            {
                "id": "orders",
                "label": "Orders",
                "description": "Emails about orders for this test business.",
                "risk": "normal",
                "route": {"assign_to": "office", "sla_minutes": 60},
                "keywords": ["Order Number"],  # stored lowercased
            },
            {
                "id": "returns",
                "label": "Returns",
                "description": "Emails about returns for this test business.",
                "risk": "normal",
                "route": {"assign_to": "office", "sla_minutes": 60},
            },  # no keywords: never chosen in rules-only mode
        ],
    }
    shop = taxonomy_from_dict(data)
    r = keyword_classify(email("Hi", "My order number is 55.", tenant_id="test_shop"), shop)
    assert r.category == "orders"
    assert r.matches == {"orders": ["order number"]}


def test_wrong_tenant_is_a_bug(tax):
    with pytest.raises(ValueError, match="tenant"):
        keyword_classify(email(tenant_id="other_shop"), tax)
