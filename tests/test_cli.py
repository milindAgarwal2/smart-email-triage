"""Tests for cli.py classify (PLAN.md §6 v0.2).

`main(argv)` is called directly; output is captured with capsys. No API key is
ever needed: `--rules-only`, or a FakeProvider put in place of make_provider().
"""

import json
from pathlib import Path

import pytest

import cli
from triage.providers import FakeProvider
from triage.store import DecisionStore

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    # Never read the real .env key or write the real data/triage.db.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLASSIFIER_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setenv("TAXONOMY_DIR", str(ROOT / "taxonomies"))
    monkeypatch.setenv("TRIAGE_DB", str(tmp_path / "triage.db"))


def write_json(tmp_path, **overrides) -> Path:
    data = {
        "tenant_id": "hvac_demo",
        "message_id": "msg-1",
        "from": "pat@example.com",
        "subject": "Invoice 4471",
        "body": "Please resend the invoice.",
    }
    data.update(overrides)
    path = tmp_path / "email.json"
    path.write_text(json.dumps({k: v for k, v in data.items() if v is not None}))
    return path


EML = """\
From: Pat Doe <pat@example.com>
To: service@example.com
Subject: No heat
Message-ID: <abc123@example.com>
Content-Type: text/plain; charset=utf-8

We have no heat and a newborn at home.
"""

HTML_EML = """\
From: pat@example.com
Subject: Billing
Content-Type: text/html; charset=utf-8

<html><body><p>Please resend the <b>invoice</b> &amp; receipt.</p></body></html>
"""


def run(capsys, *argv) -> tuple[int, dict | None, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, (json.loads(out) if out.strip() else None), err


def answer(**overrides) -> dict:
    data = {
        "category": "billing",
        "subtype": "invoice",
        "secondary_categories": [],
        "urgency": "low",
        "sentiment": "neutral",
        "confidence": 0.95,
        "reason": "Asks for an invoice.",
        "evidence": "resend the invoice",
        "extracted": {},
        "signals": [],
        "injection_suspected": False,
    }
    data.update(overrides)
    return data


# --- Input formats ------------------------------------------------------------------


def test_json_file_rules_only(capsys, tmp_path):
    code, decision, err = run(capsys, "classify", str(write_json(tmp_path)), "--rules-only")
    assert code == 0
    assert decision["category"] == "billing"
    assert decision["decided_by"] == "keywords"
    assert decision["message_id"] == "msg-1"
    assert "billing / normal -> office (1440 min) [keywords]" in err


def test_eml_file_needs_tenant_and_reads_headers(capsys, tmp_path):
    path = tmp_path / "msg.eml"
    path.write_text(EML)
    code, decision, err = run(
        capsys, "classify", str(path), "--tenant", "hvac_demo", "--rules-only"
    )
    assert code == 0
    assert decision["message_id"] == "abc123@example.com"  # <> removed
    assert decision["category"] == "emergency"
    assert decision["urgency"] == "high"  # newborn: urgency floor


def test_eml_without_tenant_is_an_input_error(capsys, tmp_path):
    path = tmp_path / "msg.eml"
    path.write_text(EML)
    code, decision, err = run(capsys, "classify", str(path), "--rules-only")
    assert code == 2
    assert decision is None
    assert "--tenant" in err


def test_html_only_eml_is_turned_into_text(capsys, tmp_path):
    path = tmp_path / "msg.eml"
    path.write_text(HTML_EML)
    code, decision, _ = run(capsys, "classify", str(path), "--tenant", "hvac_demo", "--rules-only")
    assert code == 0
    assert decision["category"] == "billing"


def test_eml_without_message_id_gets_a_stable_one(capsys, tmp_path):
    path = tmp_path / "msg.eml"
    path.write_text(HTML_EML)
    _, first, _ = run(capsys, "classify", str(path), "--tenant", "hvac_demo", "--rules-only")
    _, second, _ = run(capsys, "classify", str(path), "--tenant", "hvac_demo", "--rules-only")
    assert first["message_id"].startswith("eml-")
    assert first["message_id"] == second["message_id"]  # same file -> same id


def test_stdin(capsys, monkeypatch, tmp_path):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(write_json(tmp_path).read_text()))
    code, decision, _ = run(capsys, "classify", "-", "--rules-only")
    assert code == 0
    assert decision["category"] == "billing"


# --- Tenant picks the taxonomy (hard rule #5) ----------------------------------------


def test_tenant_flag_fills_a_missing_tenant_id(capsys, tmp_path):
    path = write_json(tmp_path, tenant_id=None)
    code, decision, _ = run(capsys, "classify", str(path), "--tenant", "hvac_demo", "--rules-only")
    assert code == 0
    assert decision["tenant_id"] == "hvac_demo"


def test_tenant_flag_never_overrides_the_file(capsys, tmp_path):
    path = write_json(tmp_path)  # tenant_id hvac_demo inside
    code, _, err = run(capsys, "classify", str(path), "--tenant", "other_shop", "--rules-only")
    assert code == 2
    assert "hvac_demo" in err and "other_shop" in err


def test_unknown_tenant_is_an_input_error(capsys, tmp_path):
    code, _, err = run(
        capsys, "classify", str(write_json(tmp_path, tenant_id="nope")), "--rules-only"
    )
    assert code == 2
    assert "unknown tenant 'nope'" in err


# --- Bad input: exit 2 with a short message, never a traceback ------------------------


def test_missing_file(capsys, tmp_path):
    code, _, err = run(capsys, "classify", str(tmp_path / "missing.json"), "--rules-only")
    assert code == 2
    assert "not found" in err
    assert "Traceback" not in err


def test_invalid_json(capsys, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    code, _, err = run(capsys, "classify", str(path), "--rules-only")
    assert code == 2
    assert "invalid email" in err


def test_json_missing_required_field(capsys, tmp_path):
    code, _, err = run(
        capsys, "classify", str(write_json(tmp_path, **{"from": None})), "--rules-only"
    )
    assert code == 2
    assert "invalid email" in err


# --- Claude mode is explicit ---------------------------------------------------------


def test_without_key_says_to_use_rules_only(capsys, tmp_path):
    code, decision, err = run(capsys, "classify", str(write_json(tmp_path)))
    assert code == 2
    assert decision is None  # never quietly switches to rules-only
    assert "ANTHROPIC_API_KEY" in err and "--rules-only" in err


def test_key_without_model_is_an_error(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    code, _, err = run(capsys, "classify", str(write_json(tmp_path)))
    assert code == 2
    assert "CLASSIFIER_MODEL" in err


def test_model_mode_uses_the_provider(capsys, tmp_path, monkeypatch):
    fake = FakeProvider([answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    code, decision, err = run(capsys, "classify", str(write_json(tmp_path)))
    assert code == 0
    assert decision["decided_by"] == "classifier"
    assert decision["subtype"] == "invoice"
    assert decision["models"]["classifier"] == "test-model"
    assert len(fake.calls) == 1
    assert "Example:" not in fake.calls[0].system  # zero-shot by default


def test_few_shot_reaches_the_classifier(capsys, tmp_path, monkeypatch):
    fake = FakeProvider([answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    run(capsys, "classify", str(write_json(tmp_path)), "--few-shot")
    assert "Example:" in fake.calls[0].system


def test_judge_flag_runs_the_judge_on_a_low_confidence_answer(capsys, tmp_path, monkeypatch):
    fake = FakeProvider([answer(confidence=0.5), answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    code, decision, err = run(capsys, "classify", str(write_json(tmp_path)), "--judge")
    assert code == 0
    assert decision["decided_by"] == "classifier+judge"
    assert decision["judge"]["verdict"] == "agree"
    assert [c.model for c in fake.calls] == ["test-model", "test-judge"]
    assert "judge: agree" in err


def test_judge_without_judge_model_is_an_error(capsys, tmp_path, monkeypatch):
    fake = FakeProvider([answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    code, _, err = run(capsys, "classify", str(write_json(tmp_path)), "--judge")
    assert code == 2 and "JUDGE_MODEL" in err
    assert fake.calls == []  # nothing spent before the setup error


def test_judge_with_rules_only_is_an_error(capsys, tmp_path):
    code, _, err = run(capsys, "classify", str(write_json(tmp_path)), "--rules-only", "--judge")
    assert code == 2 and "--rules-only" in err


# --- Saving -------------------------------------------------------------------------


def test_decision_is_saved(capsys, tmp_path):
    _, decision, _ = run(capsys, "classify", str(write_json(tmp_path)), "--rules-only")
    saved = DecisionStore(tmp_path / "triage.db").get("hvac_demo", decision["decision_id"])
    assert saved is not None
    assert saved.category == "billing"


def test_db_flag_chooses_the_file(capsys, tmp_path):
    other = tmp_path / "other.db"
    _, decision, _ = run(
        capsys, "classify", str(write_json(tmp_path)), "--rules-only", "--db", str(other)
    )
    assert DecisionStore(other).get("hvac_demo", decision["decision_id"]) is not None
    assert not (tmp_path / "triage.db").exists()


def test_no_save(capsys, tmp_path):
    code, _, _ = run(capsys, "classify", str(write_json(tmp_path)), "--rules-only", "--no-save")
    assert code == 0
    assert not (tmp_path / "triage.db").exists()


def test_save_failure_warns_but_still_succeeds(capsys, tmp_path):
    folder = tmp_path / "a_folder"
    folder.mkdir()  # a directory cannot be opened as a database
    code, decision, err = run(
        capsys, "classify", str(write_json(tmp_path)), "--rules-only", "--db", str(folder)
    )
    assert code == 0
    assert decision["category"] == "billing"
    assert "not saved" in err


# --- cli.py eval passes everything to eval/run_eval.py -----------------------------------


def test_eval_subcommand_passes_options_through(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "eval_main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert cli.main(["eval", "--rules-only", "--limit", "3"]) == 0
    assert seen["argv"] == ["--rules-only", "--limit", "3"]


# --- cli.py gen-data passes everything to eval/generate_synthetic.py ----------------------


def test_gen_data_subcommand_passes_options_through(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "gen_main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert cli.main(["gen-data", "plan", "--per-category", "2"]) == 0
    assert seen["argv"] == ["plan", "--per-category", "2"]


def test_gen_data_show_reads_candidates_without_api_key(capsys, tmp_path):
    # `show` and `merge` never call the API; a real dataset row serves as a candidate.
    dataset = Path("data/hvac/emails_synthetic.jsonl")
    first = dataset.read_text(encoding="utf-8").splitlines()[0]
    (tmp_path / "candidates.jsonl").write_text(first + "\n", encoding="utf-8")
    data = tmp_path / "emails_synthetic.jsonl"
    code = cli.main(["gen-data", "show", "--data", str(data), "--n", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "showing 1 of 1 candidates" in out


def test_gen_data_missing_candidates_is_an_error_not_a_crash(capsys, tmp_path):
    data = tmp_path / "emails_synthetic.jsonl"
    assert cli.main(["gen-data", "show", "--data", str(data)]) == 1


# --- Retrieval (v0.4): cli.py seed, and classify --retrieval ------------------------------


@pytest.fixture
def fake_embedder(monkeypatch, tmp_path):
    from triage.retrieval import FakeEmbedder

    monkeypatch.setattr(cli, "make_embedder", lambda: FakeEmbedder())
    monkeypatch.setenv("TRIAGE_CHROMA", str(tmp_path / "chroma"))


DATA = ROOT / "data" / "hvac" / "emails_synthetic.jsonl"


def test_seed_loads_only_seed_emails(capsys, fake_embedder):
    code = cli.main(["seed", str(DATA), "--tenant", "hvac_demo"])
    err = capsys.readouterr().err
    assert code == 0
    n_seed = sum('"split": "seed"' in line for line in DATA.read_text().splitlines())
    assert f"{n_seed} seed emails" in err and "eval emails are never added" in err


def test_seed_unknown_tenant_is_an_input_error(capsys, fake_embedder):
    assert cli.main(["seed", str(DATA), "--tenant", "nobody"]) == 2


def test_classify_with_retrieval_shows_examples(capsys, tmp_path, monkeypatch, fake_embedder):
    cli.main(["seed", str(DATA), "--tenant", "hvac_demo"])
    fake = FakeProvider([answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    code, decision, err = run(capsys, "classify", str(write_json(tmp_path)), "--retrieval")
    assert code == 0
    assert "<<<BEGIN_PAST_EXAMPLE>>>" in fake.calls[0].user
    assert decision["retrieval"]["used"] is True
    assert len(decision["retrieval"]["example_ids"]) == 8


def test_classify_with_retrieval_and_an_empty_store_is_an_error(
    capsys, tmp_path, monkeypatch, fake_embedder
):
    fake = FakeProvider([answer()])
    monkeypatch.setattr(cli, "make_provider", lambda: (fake, "test-model"))
    code, _, err = run(capsys, "classify", str(write_json(tmp_path)), "--retrieval")
    assert code == 2 and "cli.py seed" in err
    assert fake.calls == []  # nothing spent


def test_retrieval_with_rules_only_is_an_error(capsys, tmp_path, fake_embedder):
    code, _, err = run(capsys, "classify", str(write_json(tmp_path)), "--rules-only", "--retrieval")
    assert code == 2 and "--retrieval" in err
