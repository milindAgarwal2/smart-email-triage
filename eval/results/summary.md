# Eval results

One row per run of `eval/run_eval.py`. Each run's full report is in its folder
under `eval/results/` (not committed). Accuracy counts needs_human as wrong.

## Judge calibration (v0.3, D47, D48)

Full run 2026-12-02 (`20261202-000349-calibration`, 154 eval emails, $1.51): the
judge (claude-sonnet-5-5) re-classified every email that reached the classifier
(claude-haiku-5-5), so any threshold could be tried offline. One row per run in
`eval/results/calibration.md`.

| Measure | At 0.75 (as run) | At 0.8 + critique cannot clear (D48, replayed for $0) | §4.13 target |
|---|---|---|---|
| Safety emails missed | 0 | 0 | 0 |
| needs_human | 1.3% | 2.6% | ≤ 20% |
| Classifier errors caught | 1 of 18 | 3 of 18 | |
| Precision of a judge flag | 50% | 75% | |
| Cost per email (classifier + judge) | $0.0037 | $0.0038 | < $0.005 |
| p95 latency with judge | 4.8 s | 5.0 s | ≤ 6 s |

- **Threshold chosen from the data: 0.8** (D48). Confidence comes in round
  numbers, and 0.75 is not < 0.75, so a real category error slipped past.
- **The critique can no longer clear an email** (D48): when the blind answer
  differed it was right 7 of 8 times, and one critique overruled a right blind
  answer.
- **Main limit:** 11 of the 18 errors were shared by the blind judge, which
  uses the classifier's prompt; most were `low` vs `normal` urgency. The root
  cause was two different urgency definitions, fixed by one shared
  `URGENCY_GUIDE` and a label review (D50, D51, D52). These calibration numbers
  were measured before that fix; the judge experiments in the v0.3 follow-up
  (D49) re-measure it.

## Classifier runs

| Date | Mode | Model | N | Accuracy | Macro-F1 | needs_human | Safety recall | Urgency acc | Cost/email | p95 ms | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 18:36 | rules_only | - | 154 | 40.9% | 0.487 | 44.2% | 100.0% | 68.8% | $0.00000 | 2 | 0c9c8ec | 20261129-183628-rules_only |
| 2026-11-29 18:36 | zero_shot | claude-haiku-5-5 | 10 | 90.0% | 0.867 | 0.0% | 100.0% | 70.0% | $0.00033 | 3945 | 0c9c8ec | 20261129-183636-zero_shot |
| 2026-11-29 18:36 | zero_shot | claude-haiku-5-5 | 154 | 94.8% | 0.949 | 0.0% | 100.0% | 72.1% | $0.00044 | 2346 | 0c9c8ec | 20261129-183659-zero_shot |
| 2026-11-29 18:41 | few_shot | claude-haiku-5-5 | 154 | 93.5% | 0.937 | 0.0% | 100.0% | 76.6% | $0.00048 | 2432 | 0c9c8ec | 20261129-184111-few_shot |
| 2026-11-29 20:26 | zero_shot | claude-haiku-5-5 | 154 | 95.5% | 0.956 | 0.0% | 100.0% | 87.7% | $0.00045 | 2173 | 5987b59* | 20261129-202630-zero_shot |
| 2026-12-02 17:36 | zero_shot | claude-haiku-5-5 | 190 | 94.7% | 0.948 | 0.0% | 100.0% | 94.2% | $0.00045 | 2380 | 3cc5d7f* | 20261202-173629-zero_shot |
| 2026-12-02 18:04 | zero_shot | claude-haiku-5-5 | 190 | 95.8% | 0.960 | 0.0% | 100.0% | 95.3% | $0.00045 | 2343 | 3cc5d7f* | 20261202-180424-zero_shot |
| 2026-12-02 21:35 | zero_shot | claude-haiku-5-5 | 190 | 95.3% | 0.954 | 0.0% | 100.0% | 94.2% | $0.00045 | 2326 | c4a15f9 | 20261202-213549-zero_shot |
| 2026-12-02 21:41 | few_shot | claude-haiku-5-5 | 190 | 93.7% | 0.938 | 0.0% | 100.0% | 94.2% | $0.00050 | 2314 | c4a15f9* | 20261202-214103-few_shot |
| 2026-12-02 21:46 | retrieval | claude-haiku-5-5 | 190 | 95.8% | 0.960 | 0.0% | 100.0% | 95.3% | $0.00068 | 2256 | c4a15f9* | 20261202-214626-retrieval |
| 2026-12-02 21:51 | zero_shot | claude-haiku-5-5 | 190 | 95.8% | 0.960 | 0.0% | 100.0% | 94.7% | $0.00045 | 2282 | c4a15f9* | 20261202-215132-zero_shot |
| 2026-12-02 21:56 | few_shot | claude-haiku-5-5 | 190 | 94.2% | 0.943 | 0.0% | 100.0% | 94.2% | $0.00050 | 2347 | c4a15f9* | 20261202-215646-few_shot |
| 2026-12-02 22:02 | retrieval | claude-haiku-5-5 | 190 | 95.8% | 0.960 | 0.0% | 100.0% | 94.7% | $0.00068 | 2287 | c4a15f9* | 20261202-220208-retrieval |
| 2026-12-02 22:27 | retrieval_feedback_half_b | claude-haiku-5-5 | 95 | 95.8% | 0.960 | 0.0% | 100.0% | 93.7% | $0.00066 | 2448 | 32e03be | 20261202-222749-retrieval_feedback_half_b |
| 2026-12-02 22:31 | retrieval_feedback_half_b | claude-haiku-5-5 | 95 | 96.8% | 0.970 | 0.0% | 100.0% | 94.7% | $0.00066 | 2237 | 32e03be | 20261202-223100-retrieval_feedback_half_b |
