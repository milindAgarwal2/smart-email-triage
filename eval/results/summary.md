# Eval results

One row per run of `eval/run_eval.py`. Each run's full report is in its folder
under `eval/results/` (not committed). Accuracy counts needs_human as wrong.

| Date | Mode | Model | N | Accuracy | Macro-F1 | needs_human | Safety recall | Urgency acc | Cost/email | p95 ms | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 18:36 | rules_only | - | 154 | 40.9% | 0.487 | 44.2% | 100.0% | 68.8% | $0.00000 | 2 | 0c9c8ec | 20261129-183628-rules_only |
| 2026-11-29 18:36 | zero_shot | claude-haiku-5-5 | 10 | 90.0% | 0.867 | 0.0% | 100.0% | 70.0% | $0.00033 | 3945 | 0c9c8ec | 20261129-183636-zero_shot |
| 2026-11-29 18:36 | zero_shot | claude-haiku-5-5 | 154 | 94.8% | 0.949 | 0.0% | 100.0% | 72.1% | $0.00044 | 2346 | 0c9c8ec | 20261129-183659-zero_shot |
| 2026-11-29 18:41 | few_shot | claude-haiku-5-5 | 154 | 93.5% | 0.937 | 0.0% | 100.0% | 76.6% | $0.00048 | 2432 | 0c9c8ec | 20261129-184111-few_shot |
| 2026-11-29 20:26 | zero_shot | claude-haiku-5-5 | 154 | 95.5% | 0.956 | 0.0% | 100.0% | 87.7% | $0.00045 | 2173 | 5987b59* | 20261129-202630-zero_shot |
| 2026-12-02 17:36 | zero_shot | claude-haiku-5-5 | 190 | 94.7% | 0.948 | 0.0% | 100.0% | 94.2% | $0.00045 | 2380 | 3cc5d7f* | 20261202-173629-zero_shot |
| 2026-12-02 18:04 | zero_shot | claude-haiku-5-5 | 190 | 95.8% | 0.960 | 0.0% | 100.0% | 95.3% | $0.00045 | 2343 | 3cc5d7f* | 20261202-180424-zero_shot |
