"""Tests for triage/evaluation.py: the eval runner (PLAN.md §6 v0.2, §7.3).

A tiny temporary dataset, rules-only or FakeProvider: no key, $0.
"""

import json
from pathlib import Path

import pytest

from triage.dataset import load_dataset
from triage.evaluation import estimate_cost, pick_emails, run_eval
from triage.providers import FakeProvider, ProviderError
from triage.taxonomy import load_taxonomy

HVAC_PATH = Path(__file__).resolve().parents[1] / "taxonomies" / "hvac.yaml"


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(HVAC_PATH)


def row(id_, category, subject, body, *, urgency="normal", subtype=None, split="eval", **kw):
    data = {
        "id": id_,
        "subject": subject,
        "body": body,
        "from": "pat@example.com",
        "gold_category": category,
        "gold_subtype": subtype,
        "gold_urgency": urgency,
        "gold_secondary": [],
        "gold_signals": [],
        "tags": [],
        "split": split,
        "source": "hand",
    }
    data.update(kw)
    return data


ROWS = [
    # rules-only: safety rule -> right
    row("e1", "safety_hazard", "Gas", "I smell gas in the kitchen.", urgency="critical",
        subtype="gas_smell", tags=["safety_indirect"]),
    # rules-only: keyword "invoice" -> billing, right
    row("e2", "billing", "Invoice", "Please resend the invoice.", subtype="invoice"),
    # rules-only: keyword "no heat" + newborn -> emergency/high, right
    row("e3", "emergency", "No heat", "We have no heat and a newborn.", urgency="high",
        subtype="no_heat", tags=["vulnerable_occupant"]),
    # rules-only: no keyword -> needs_human (wrong)
    row("e4", "feedback_other", "Hi", "Are you open Saturdays?", subtype="general",
        tags=["vague"]),
    # rules-only: "tune-up" -> maintenance, but gold is scheduling (wrong)
    row("e5", "scheduling", "Visit", "When is my tune-up?", subtype="eta",
        gold_signals=["churn_risk"]),
    # seed: must never be scored (hard rule #6)
    row("s1", "billing", "Invoice", "Invoice please.", split="seed"),
]  # fmt: skip


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "emails.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return load_dataset(path)


def answer(category, subtype=None, urgency="normal", confidence=0.9, signals=()):
    return {
        "category": category,
        "subtype": subtype,
        "secondary_categories": [],
        "urgency": urgency,
        "sentiment": "neutral",
        "confidence": confidence,
        "reason": "",
        "evidence": "",
        "extracted": {},
        "signals": [{"id": s, "evidence": "x"} for s in signals],
        "injection_suspected": False,
    }


def go(dataset, tax, tmp_path, provider=None, model=None, **kw):
    return run_eval(
        dataset,
        tax,
        provider,
        model,
        results_root=tmp_path / "results",
        summary_path=tmp_path / "results" / "summary.md",
        **kw,
    )


# --- Which emails are scored ------------------------------------------------------------


def test_seed_rows_are_never_scored(dataset, tax, tmp_path):
    run = go(dataset, tax, tmp_path)
    ids = [json.loads(line)["id"] for line in (run.out_dir / "predictions.jsonl").open()]
    assert "s1" not in ids
    assert run.metrics["n"] == 5
    assert run.metrics["n_seed_skipped"] == 1


def test_limit_takes_categories_in_turn(dataset):
    picked = pick_emails(dataset, limit=3)
    # round-robin over gold categories, first email of each in file order
    assert [e.id for e in picked] == ["e1", "e2", "e3"]
    assert all(e.split == "eval" for e in pick_emails(dataset))


# --- Rules-only metrics (worked out by hand from ROWS) ----------------------------------


def test_rules_only_metrics(dataset, tax, tmp_path):
    m = go(dataset, tax, tmp_path).metrics

    assert m["mode"] == "rules_only"
    assert m["accuracy"] == pytest.approx(3 / 5)  # e1, e2, e3
    assert m["needs_human_rate"] == pytest.approx(1 / 5)  # e4
    assert m["accuracy_decided"] == pytest.approx(3 / 4)
    assert m["safety"]["recall"] == 1.0
    assert m["safety"]["missed"] == []
    # urgency: e1 critical, e2 normal, e3 high, e4 normal (fallback), e5 normal -> 5/5
    assert m["urgency_accuracy"] == 1.0
    # subtype is only scored where the category is right and gold has one:
    # e1 gas_smell (safety rule gives gas_smell), e2 and e3 (keywords give none)
    assert m["subtype_accuracy"] == pytest.approx(1 / 3)
    assert m["signals"]["recall"] == 0.0  # rules-only finds no signals
    assert m["per_tag"]["vulnerable_occupant"] == {"n": 1, "accuracy": 1.0}
    assert m["per_tag"]["vague"] == {"n": 1, "accuracy": 0.0}
    assert m["cost"]["total_usd"] == 0.0
    assert m["stopped_early"] is False


def test_run_details_are_recorded(dataset, tax, tmp_path):
    run_info = go(dataset, tax, tmp_path).metrics["run"]
    assert run_info["taxonomy_version"] == tax.version
    assert run_info["taxonomy_hash"]
    assert run_info["prompt_hash"] is None  # no prompt in rules-only
    assert "git_commit" in run_info and "git_dirty" in run_info
    assert run_info["date"]


# --- Output files ---------------------------------------------------------------------


def test_all_output_files_are_written(dataset, tax, tmp_path):
    run = go(dataset, tax, tmp_path)
    assert run.out_dir.parent == tmp_path / "results"
    assert run.out_dir.name.endswith("-rules_only")
    for name in ("predictions.jsonl", "metrics.json", "confusion.csv", "report.md"):
        assert (run.out_dir / name).exists(), name

    first = json.loads((run.out_dir / "predictions.jsonl").read_text().splitlines()[0])
    assert {"id", "gold_category", "category", "correct", "decided_by", "decision"} <= set(first)

    csv_text = (run.out_dir / "confusion.csv").read_text()
    assert csv_text.splitlines()[0].startswith("gold \\ predicted,safety_hazard,")
    assert "needs_human" in csv_text.splitlines()[0]


def test_summary_md_gets_one_row_per_run(dataset, tax, tmp_path):
    go(dataset, tax, tmp_path)
    go(dataset, tax, tmp_path)
    text = (tmp_path / "results" / "summary.md").read_text()
    rows = [line for line in text.splitlines() if "| rules_only |" in line]
    assert len(rows) == 2
    assert text.count("| Date |") == 1  # header written once


def test_two_runs_in_the_same_second_get_different_folders(dataset, tax, tmp_path):
    a = go(dataset, tax, tmp_path)
    b = go(dataset, tax, tmp_path)
    assert a.out_dir != b.out_dir


# --- Safety recall below 1.0 is a FAIL ------------------------------------------------------


def test_missed_safety_email_is_a_fail(tax, tmp_path):
    # A safety email the rules do not catch and the model gets wrong.
    path = tmp_path / "emails.jsonl"
    hidden = row("x1", "safety_hazard", "Hmm", "There is a faint odd odour upstairs.",
                 urgency="critical")  # fmt: skip
    path.write_text(json.dumps(hidden) + "\n")
    fake = FakeProvider([answer("repair", "other")])
    run = go(load_dataset(path), tax, tmp_path, fake, "test-model")

    assert run.metrics["safety"]["recall"] == 0.0
    assert run.metrics["safety"]["missed"] == ["x1"]
    report = (run.out_dir / "report.md").read_text()
    assert "FAIL" in report.split("\n## ")[0]  # at the top, before any section


# --- Model mode with FakeProvider -----------------------------------------------------


def test_model_mode_scores_confidence_and_signals(dataset, tax, tmp_path):
    # e1 is decided by the safety rule: no call. Four scripted answers for e2..e5.
    fake = FakeProvider(
        [
            answer("billing", "invoice", confidence=0.95),
            answer("emergency", "no_heat", urgency="high", confidence=0.9),
            answer("feedback_other", "general", confidence=0.6),
            answer("scheduling", "eta", confidence=0.85, signals=["churn_risk"]),
        ]
    )
    run = go(dataset, tax, tmp_path, fake, "test-model", few_shot=True)
    m = run.metrics

    assert len(fake.calls) == 4
    assert "Example:" in fake.calls[0].system  # few-shot reached the classifier
    assert m["mode"] == "few_shot"
    assert run.out_dir.name.endswith("-few_shot")
    assert m["model"] == "test-model"
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["signals"]["recall"] == 1.0 and m["signals"]["precision"] == 1.0
    assert m["run"]["prompt_hash"]
    assert sum(b["n"] for b in m["calibration"]) == 4  # the safety email has no confidence


def test_zero_shot_is_the_default(dataset, tax, tmp_path):
    fake = FakeProvider([answer("billing")] * 4)
    run = go(dataset, tax, tmp_path, fake, "test-model")
    assert run.metrics["mode"] == "zero_shot"
    assert "Example:" not in fake.calls[0].system


def test_unknown_price_makes_cost_unknown(dataset, tax, tmp_path, monkeypatch):
    import triage.providers as providers

    class PricelessFake(FakeProvider):
        def complete_json(self, **kw):
            result = super().complete_json(**kw)
            return providers.JsonResult(result.data, providers.Usage(10, 20, None), result.model)

    fake = PricelessFake([answer("billing")] * 4)
    m = go(dataset, tax, tmp_path, fake, "unpriced-model").metrics
    assert m["cost"]["total_usd"] is None  # never reported as $0


# --- Stop early when the provider keeps failing ------------------------------------------


def test_stops_after_five_provider_errors_in_a_row(tax, tmp_path):
    path = tmp_path / "emails.jsonl"
    rows = [row(f"r{i}", "billing", "Invoice", f"Invoice {i} please.") for i in range(8)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    fake = FakeProvider([ProviderError("credit balance too low")] * 8)

    run = go(load_dataset(path), tax, tmp_path, fake, "test-model")

    assert len(fake.calls) == 5
    assert run.metrics["stopped_early"] is True
    assert run.metrics["n"] == 5  # scored what it processed
    assert run.metrics["provider_errors"] == 5
    assert "STOPPED EARLY" in (run.out_dir / "report.md").read_text()
    assert "stopped early" in (tmp_path / "results" / "summary.md").read_text()


def test_a_success_resets_the_error_count(tax, tmp_path):
    path = tmp_path / "emails.jsonl"
    rows = [row(f"r{i}", "billing", "Invoice", f"Invoice {i} please.") for i in range(9)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    errors = [ProviderError("overloaded")] * 4
    fake = FakeProvider([*errors, answer("billing"), *errors])

    run = go(load_dataset(path), tax, tmp_path, fake, "test-model")
    assert run.metrics["stopped_early"] is False
    assert run.metrics["n"] == 9


# --- Dry run: cost estimate, never calls a provider ----------------------------------------


def test_estimate_counts_only_emails_that_reach_the_model(dataset, tax):
    est = estimate_cost(dataset, tax, "claude-haiku-5-5")
    assert est.n_emails == 5
    assert est.n_model_calls == 4  # e1 is decided by the safety rule
    assert est.input_tokens > 0
    assert 0 < est.low_usd < est.high_usd


def test_few_shot_prompt_costs_more(dataset, tax):
    zero = estimate_cost(dataset, tax, "claude-haiku-5-5")
    few = estimate_cost(dataset, tax, "claude-haiku-5-5", few_shot=True)
    assert few.input_tokens > zero.input_tokens


def test_estimate_for_an_unpriced_model_is_unknown(dataset, tax):
    est = estimate_cost(dataset, tax, "unpriced-model")
    assert est.low_usd is None and est.high_usd is None


def test_untracked_files_do_not_mark_a_run_dirty(dataset, tax, tmp_path, monkeypatch):
    import triage.evaluation as evaluation

    calls = []

    def fake_git(*args):
        calls.append(args)
        return "" if args[0] == "status" else "abc1234"

    monkeypatch.setattr(evaluation, "_git", fake_git)
    run = go(dataset, tax, tmp_path)
    assert ("status", "--porcelain", "--untracked-files=no") in calls
    assert run.metrics["run"]["git_dirty"] is False
    assert "| abc1234 |" in (tmp_path / "results" / "summary.md").read_text()


@pytest.mark.parametrize(
    ("status", "dirty"),
    [
        (" M eval/results/summary.md", False),  # the run's own row from an earlier run
        (" M eval/results/summary.md\n M eval/results/calibration.md", False),
        (" M eval/results/summary.md\n M triage/pipeline.py", True),  # real code change
        ("M  taxonomies/hvac.yaml", True),
    ],
)
def test_result_logs_do_not_mark_a_run_dirty(dataset, tax, tmp_path, monkeypatch, status, dirty):
    # Each run appends to summary.md (tracked); that must not flag the next run as dirty.
    import triage.evaluation as evaluation

    monkeypatch.setattr(
        evaluation, "_git", lambda *a: status.strip() if a[0] == "status" else "abc1234"
    )
    assert go(dataset, tax, tmp_path).metrics["run"]["git_dirty"] is dirty


# --- Retrieval mode (v0.4, F-13) ----------------------------------------------------------


def seeded_store(dataset, tax):
    from triage.retrieval import ExampleStore, FakeEmbedder, make_client, seed_store

    store = ExampleStore(tax, FakeEmbedder(), make_client(_tmp_chroma()))
    seed_store(store, dataset)
    return store


_CHROMA_DIRS: list = []


def _tmp_chroma():
    import tempfile

    d = tempfile.TemporaryDirectory()
    _CHROMA_DIRS.append(d)  # kept alive until the test module ends
    return d.name


def test_retrieval_mode_shows_seed_examples_and_records_them(dataset, tax, tmp_path):
    fake = FakeProvider([answer("billing", "invoice")] * 4)
    run = go(dataset, tax, tmp_path, fake, "test-model", retriever=seeded_store(dataset, tax))
    assert run.metrics["mode"] == "retrieval"
    assert run.out_dir.name.endswith("-retrieval")
    assert "<<<BEGIN_PAST_EXAMPLE>>>" in fake.calls[0].user  # the seed email s1 was shown
    rec = next(r for r in run.records if r["id"] == "e2")
    assert rec["example_ids"] == ["s1"] and rec["best_similarity"] is not None
    assert rec["novel"] in (True, False)
    assert run.metrics["retrieval"]["n_with_examples"] == 4  # e1 was a safety-rule decision
    assert "| retrieval |" in (tmp_path / "results" / "summary.md").read_text()


def test_few_shot_and_retrieval_together_have_their_own_mode_name(dataset, tax, tmp_path):
    fake = FakeProvider([answer("billing")] * 4)
    run = go(dataset, tax, tmp_path, fake, "test-model", few_shot=True,
             retriever=seeded_store(dataset, tax))  # fmt: skip
    assert run.metrics["mode"] == "few_shot_retrieval"


def test_runs_without_retrieval_record_no_examples(dataset, tax, tmp_path):
    run = go(dataset, tax, tmp_path, FakeProvider([answer("billing")] * 4), "test-model")
    assert "retrieval" not in run.metrics
    assert all(r["example_ids"] == [] for r in run.records)


def test_an_eval_email_retrieved_as_an_example_stops_the_run(dataset, tax, tmp_path):
    # Hard rule #6: if an eval email is ever in the store, its own label would leak.
    from triage.retrieval import Example
    from triage.schemas import Urgency

    class LeakyRetriever:
        tenant_id = tax.tenant_id

        def similar(self, email):
            msg_id = email.message_id.strip("<>").split("@")[0]
            return [Example(msg_id, "text", "billing", None, Urgency.NORMAL, "seed", 1.0)]

    fake = FakeProvider([answer("billing")] * 4)
    with pytest.raises(ValueError, match="leak"):
        go(dataset, tax, tmp_path, fake, "test-model", retriever=LeakyRetriever())


def test_retrieval_estimate_costs_more_and_k_zero_changes_nothing(dataset, tax):
    zero = estimate_cost(dataset, tax, "claude-haiku-5-5")
    assert estimate_cost(dataset, tax, "claude-haiku-5-5", retrieval_k=0) == zero
    rag = estimate_cost(dataset, tax, "claude-haiku-5-5", retrieval_k=8)
    assert rag.input_tokens > zero.input_tokens
    assert rag.n_model_calls == zero.n_model_calls


def test_eval_main_retrieval_dry_run_needs_no_key(capsys, monkeypatch, tmp_path):
    from triage.evaluation import eval_main

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CLASSIFIER_MODEL", "claude-haiku-5-5")
    assert eval_main(["--dry-run", "--retrieval", "--results", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "retrieval" in out and "estimated cost" in out


def test_eval_main_retrieval_with_rules_only_is_an_error(capsys, tmp_path):
    from triage.evaluation import eval_main

    assert eval_main(["--rules-only", "--retrieval", "--results", str(tmp_path)]) == 2
    assert "--retrieval" in capsys.readouterr().err


# --- Simulated feedback loop (v0.4 step 4): halves A and B --------------------------------


def test_halves_are_disjoint_balanced_and_stable(dataset):
    from triage.evaluation import split_halves

    halves = split_halves(dataset)
    eval_ids = {e.id for e in dataset if e.split == "eval"}
    assert set(halves) == eval_ids  # every eval email, no seed email
    a = {i for i, h in halves.items() if h == "A"}
    b = {i for i, h in halves.items() if h == "B"}
    assert a and b and not a & b and abs(len(a) - len(b)) <= 1
    assert split_halves(list(reversed(dataset))) == halves  # file order does not matter


def test_halves_on_the_real_dataset_balance_every_category():
    from collections import Counter

    from triage.evaluation import split_halves

    data = load_dataset(Path(__file__).resolve().parents[1] / "data/hvac/emails_synthetic.jsonl")
    halves = split_halves(data)
    gold = {e.id: e.gold_category for e in data}
    per = Counter((gold[i], h) for i, h in halves.items())
    for cat in {gold[i] for i in halves}:
        assert abs(per[(cat, "A")] - per[(cat, "B")]) <= 1, cat


def test_reviewed_emails_join_the_store_as_human_confirmed(dataset, tax, tmp_path, monkeypatch):
    import triage.evaluation as evaluation
    from triage.retrieval import FakeEmbedder

    monkeypatch.setattr(evaluation, "make_embedder", lambda: FakeEmbedder())
    reviewed = [e for e in dataset if e.id in ("e2", "e4")]
    store, info = evaluation.build_eval_store(dataset, tax, tmp_path / "c", reviewed=reviewed)
    assert info["n_examples"] == 1 and info["n_reviewed"] == 2
    assert store.count() == 3
    found = store.similar(reviewed[0].to_email_in(tax.tenant_id), k=3)
    assert {x.source for x in found if x.example_id in ("e2", "e4")} == {"human_confirmed"}


def write_rows(tmp_path):
    path = tmp_path / "emails.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return str(path)


def test_feedback_needs_retrieval_and_a_half(capsys, tmp_path):
    from triage.evaluation import eval_main

    data = write_rows(tmp_path)
    assert eval_main(["--data", data, "--feedback", "--half", "B", "--dry-run"]) == 2
    assert eval_main(["--data", data, "--feedback", "--retrieval", "--dry-run"]) == 2
    assert "--feedback" in capsys.readouterr().err


def test_feedback_run_scores_only_half_b_and_shows_half_a(capsys, tmp_path, monkeypatch):
    import triage.evaluation as evaluation
    import triage.providers as providers
    from triage.evaluation import eval_main, split_halves
    from triage.retrieval import FakeEmbedder

    data = write_rows(tmp_path)
    halves = split_halves(load_dataset(Path(data)))
    fake = FakeProvider([answer("billing")] * 10)
    monkeypatch.setattr(providers, "classifier_from_env", lambda: (fake, "test-model"))
    monkeypatch.setattr(evaluation, "make_embedder", lambda: FakeEmbedder())
    results = tmp_path / "results"
    code = eval_main(["--data", data, "--retrieval", "--feedback", "--half", "B",
                      "--results", str(results)])  # fmt: skip
    assert code == 0
    [out_dir] = [p for p in results.iterdir() if p.is_dir()]
    assert out_dir.name.endswith("-retrieval_feedback_half_b")
    records = [
        json.loads(line) for line in (out_dir / "predictions.jsonl").read_text().splitlines()
    ]
    assert {r["id"] for r in records} == {i for i, h in halves.items() if h == "B"}
    half_a = {i for i, h in halves.items() if h == "A"}
    shown = {x for r in records for x in r["example_ids"]}
    assert shown & half_a  # reviewed half-A emails are used as examples
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["retrieval"]["n_reviewed"] == len(half_a)


def test_half_without_feedback_scores_that_half_only(dataset, capsys, tmp_path):
    from triage.evaluation import eval_main, split_halves

    data = write_rows(tmp_path)
    results = tmp_path / "results"
    assert eval_main(["--data", data, "--rules-only", "--half", "A",
                      "--results", str(results)]) == 0  # fmt: skip
    [out_dir] = [p for p in results.iterdir() if p.is_dir()]
    assert out_dir.name.endswith("-rules_only_half_a")
    n = sum(1 for _ in (out_dir / "predictions.jsonl").read_text().splitlines())
    assert n == sum(h == "A" for h in split_halves(dataset).values())
