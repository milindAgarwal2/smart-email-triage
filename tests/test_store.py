"""Tests for triage/store.py: the SQLite decision log (PLAN.md §4.11; F-28, D38).

    store = DecisionStore(path)
    store.save(decision)                       # True, or False (logged) on any error
    store.get(tenant_id, decision_id)          # Decision | None
    store.latest_for_message(tenant_id, msg)   # Decision | None
    store.list(tenant_id, limit=50)            # newest first

Every read needs a tenant_id (hard rule #5). save() never raises (hard rule #4).
Real temp files only; the repo's data/triage.db is never touched.
"""

import sqlite3
from pathlib import Path

import pytest

from triage.pipeline import run_pipeline
from triage.providers import FakeProvider, ProviderError
from triage.schemas import DecidedBy, Decision, EmailIn
from triage.store import SCHEMA_VERSION, DecisionStore, default_db_path
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"
MODEL = "test-classifier-model"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


@pytest.fixture
def store(tmp_path):
    return DecisionStore(tmp_path / "triage.db")


def email(subject="Invoice 4471", body="Please resend the invoice.", message_id="msg-1"):
    return EmailIn.model_validate(
        {
            "tenant_id": "hvac_demo",
            "message_id": message_id,
            "from": "pat@example.com",
            "subject": subject,
            "body": body,
        }
    )


def answer(**overrides) -> dict:
    data = {
        "category": "emergency",
        "subtype": "no_heat",
        "secondary_categories": [],
        "urgency": "high",
        "sentiment": "negative",
        "confidence": 0.9,
        "reason": "Furnace is down.",
        "evidence": "furnace stopped",
        "extracted": {"equipment": "furnace"},
        "signals": [{"id": "churn_risk", "evidence": "calling someone else"}],
        "injection_suspected": False,
    }
    data.update(overrides)
    return data


def classified(tax, **kw) -> Decision:
    return run_pipeline(email(**kw), tax, FakeProvider([answer()]), MODEL)


# --- Save and read back -------------------------------------------------------------


def test_save_then_get_returns_the_same_decision(tax, store):
    d = classified(tax)
    assert store.save(d) is True
    assert store.get("hvac_demo", d.decision_id) == d  # every field, incl. signals


@pytest.mark.parametrize(
    "make",
    [
        lambda tax: run_pipeline(email(body="I smell gas."), tax, provider=None),  # safety
        lambda tax: run_pipeline(email(), tax, provider=None),  # keywords
        lambda tax: run_pipeline(  # fallback after a provider error
            email(), tax, FakeProvider([ProviderError("overloaded")]), MODEL
        ),
    ],
    ids=["safety_rule", "keywords", "fallback"],
)
def test_every_kind_of_decision_round_trips(tax, store, make):
    d = make(tax)
    assert store.save(d)
    assert store.get("hvac_demo", d.decision_id) == d


def test_unknown_decision_id_is_none(store):
    assert store.get("hvac_demo", "dec_missing") is None


def test_columns_hold_the_queryable_fields(tax, store, tmp_path):
    d = classified(tax)
    store.save(d)
    with sqlite3.connect(tmp_path / "triage.db") as conn:
        row = conn.execute(
            "SELECT tenant_id, message_id, taxonomy_version, category, subtype, urgency,"
            " decided_by, needs_human, confidence, cost_usd FROM decisions"
        ).fetchone()
    assert row == ("hvac_demo", "msg-1", tax.version, "emergency", "no_heat", "high",
                   "classifier", 0, 0.9, 0.0)  # fmt: skip


def test_no_email_text_is_stored(tax, store, tmp_path):
    secret = "Please resend the invoice to my neighbour Zebedee."
    store.save(run_pipeline(email(body=secret), tax, provider=None))
    raw = (tmp_path / "triage.db").read_bytes()
    assert b"Zebedee" not in raw


# --- Tenant isolation (hard rule #5) -----------------------------------------------


def test_other_tenant_cannot_read_a_decision(tax, store):
    d = classified(tax)
    store.save(d)
    assert store.get("other_shop", d.decision_id) is None
    assert store.latest_for_message("other_shop", "msg-1") is None
    assert store.list("other_shop") == []


def test_list_only_returns_own_tenant_newest_first(tax, store):
    first = classified(tax, message_id="m1")
    second = classified(tax, message_id="m2")
    other = classified(tax, message_id="m3").model_copy(update={"tenant_id": "other_shop"})
    for d in (first, second, other):
        store.save(d)

    assert [d.decision_id for d in store.list("hvac_demo")] == [
        second.decision_id,
        first.decision_id,
    ]
    assert [d.decision_id for d in store.list("hvac_demo", limit=1)] == [second.decision_id]


# --- Same email triaged again (idempotency, v0.5) -------------------------------------


def test_latest_for_message_returns_the_newest(tax, store):
    old = classified(tax)
    new = run_pipeline(email(), tax, provider=None)  # same message_id, triaged later
    store.save(old)
    store.save(new)
    assert store.latest_for_message("hvac_demo", "msg-1") == new
    assert store.latest_for_message("hvac_demo", "msg-unknown") is None


# --- Never crash (hard rule #4) -------------------------------------------------------


def test_duplicate_decision_id_is_refused(tax, store):
    d = classified(tax)
    assert store.save(d) is True
    assert store.save(d) is False
    assert len(store.list("hvac_demo")) == 1


def test_broken_database_returns_false_instead_of_raising(tax, tmp_path, caplog):
    bad = tmp_path / "not_a_db.db"
    bad.write_text("this is not sqlite")
    store = DecisionStore(bad)
    assert store.save(classified(tax)) is False
    assert "could not save decision" in caplog.text


def test_unwritable_path_returns_false(tax, tmp_path):
    folder = tmp_path / "a_folder"
    folder.mkdir()
    store = DecisionStore(folder)  # a directory, not a file
    assert store.save(classified(tax)) is False


def test_creating_a_store_never_raises(tmp_path):
    DecisionStore(tmp_path / "missing" / "dir" / "triage.db")  # parent created on save


def test_parent_folder_is_created(tax, tmp_path):
    store = DecisionStore(tmp_path / "new" / "triage.db")
    assert store.save(classified(tax))
    assert (tmp_path / "new" / "triage.db").exists()


# --- Schema version and path ---------------------------------------------------------


def test_schema_version_is_recorded(tax, store, tmp_path):
    store.save(classified(tax))
    with sqlite3.connect(tmp_path / "triage.db") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_newer_schema_version_is_refused(tax, tmp_path, caplog):
    path = tmp_path / "triage.db"
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    assert DecisionStore(path).save(classified(tax)) is False
    assert "schema version" in caplog.text


def test_default_path_comes_from_env(monkeypatch):
    monkeypatch.delenv("TRIAGE_DB", raising=False)
    assert default_db_path() == Path("data/triage.db")
    monkeypatch.setenv("TRIAGE_DB", "/tmp/elsewhere.db")
    assert default_db_path() == Path("/tmp/elsewhere.db")


def test_decided_by_values_are_stored_as_text(tax, store):
    d = run_pipeline(email(), tax, provider=None)
    store.save(d)
    assert store.get("hvac_demo", d.decision_id).decided_by == DecidedBy.KEYWORDS
