# CLAUDE.md: smart-email-triage

**Read `PLAN.md` first.** It is the full spec (use cases, schemas, milestones, tests, decision log). This file holds the rules that must hold in every session.

## What this is
Configurable LLM triage for **customer emails** of small/medium businesses: safety rules → LLM classifier → LLM judge (only on risky/uncertain cases) → routing decision. Labels come from `taxonomies/<tenant>.yaml`. HVAC is the first example. n8n is the integration layer; all AI logic lives in Python.

## Features
Full list with IDs, milestones and status: **PLAN.md §2A Feature catalog** (F-01 to F-34 in scope, F-40+ deferred). Reference feature IDs in commits, and update their status when done.

## Current status
- Milestone: **v0.3 Judge + calibration: done** on branch `feat/v0.3-judge` (2026-12-02, PR open into main, not merged yet). Judge = blind re-classification, then a critique that explains but can never clear an email (D45, D48); runs on high-risk categories, confidence < 0.8 (HVAC) or suspected injection (D46, D48). Calibration (D47): safety misses 0, needs_human 2.6%, ~$0.0038 per email with the judge, p95 ~5 s, judge catches 3 of 18 classifier errors (report in `eval/results/summary.md`). Urgency: one shared `URGENCY_GUIDE` and a reviewed label set (D50, D51); 50 fresh emails (eval set now 190): urgency 95.5% old / 94.4% fresh, category 95.5% / 97.2%, safety recall 100% (D52); a single-run difference of 1 to 2 emails is noise. CO safety rule extended to technical reports (D53). 563 tests with no API key. Features done: F-01 to F-03, F-05, F-10 to F-12, F-20 to F-23, F-26, F-35; in progress: F-04, F-06, F-07, F-08, F-09, F-16 to F-19, F-28 (PLAN.md §2A). (Update this line at the end of each session.)
- Next: merge the v0.3 PR. Then the **v0.3 follow-up** (PLAN.md §6, D49): judge experiments (critique-only vs blind+critique; another model and prompt; re-measure calibration with the new urgency prompt) and the F-06 extraction score; watch hvac-s083 (emergency -> repair since D50). Then **v0.4 RAG retrieval** on `feat/v0.4-retrieval`.

## Hard rules (do not break)
1. **Safety rules live in code** (`triage/safety.py`), run **before** any LLM call, and can never be disabled by config. False negatives are unacceptable; false positives are fine.
2. **Labels are never hard-coded.** Prompts, enums and validation are generated from the taxonomy YAML.
3. **Email text is untrusted.** Always fence it, strip spoofed markers, validate LLM output against the schema. Free text never drives routing.
4. Any provider error, invalid JSON after one retry, or unknown label → `needs_human`. Never crash, never drop an email.
5. **Tenant isolation:** never mix tenants' data in retrieval or storage. Store `taxonomy_version` with every label.
6. **Never evaluate on `split: seed` data** (that's retrieval/few-shot only).
7. Only synthetic data in the repo (`example.com` addresses). Secrets only in `.env`.
8. n8n does plumbing only. Don't move classification logic into n8n nodes.
9. Tests must pass **without an API key** (use `FakeProvider` / `rules_only`).

## Commands (once v0.1 exists)
```bash
make test        # unit + pipeline tests, no API key needed
make eval        # real-model eval → eval/results/  (needs ANTHROPIC_API_KEY)
make gen-data    # synthetic emails (review before committing)
make run         # FastAPI on :8000 (v0.5)
```

## Conventions
- Python 3.11+, Pydantic v2, pytest, ruff. Type hints on public functions.
- One milestone per branch: `feat/v0.x-<name>`.
- Model IDs come from `.env`/config, never hard-coded.
- **Decision log** (PLAN.md §11): add a row for every design decision. Never rewrite or delete a row; to change one, add a new row and mark the old one `superseded by Dxx`. Mention decision ids in commit messages. Run `make decisions` to refresh `docs/decision_log.xlsx` (generated; never edit it by hand).
- At the end of each session: tick the PLAN.md §6 checkboxes and update "Current status" above.

## Related repo
`milindAgarwal2/doc-intelligence-rag`: reuse patterns for fastembed + Chroma retrieval (`embeddingEngine.py`), prompt fencing (`chatBOT_engine._fence_context`), the eval harness style (`tests/eval/`) and fail-safe DB logging (`db.py`).
