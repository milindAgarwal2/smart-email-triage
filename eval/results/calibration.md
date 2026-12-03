# Judge calibration runs

One row per run of `eval/calibrate_judge.py` (the judge on every email that
reaches the model). Full report in each run's folder under `eval/results/`.
"At current" = with the taxonomy's `judge_below_confidence` at the time.

| Date | Classifier | Judge | N | Judged | Precision | Catch rate | needs_human at current | Missed safety at current | Judge $/email at current | Commit | Folder |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-01 23:58 | claude-haiku-5-5 | claude-sonnet-5-5 | 10 | 7 | 100.0% | 50.0% | 10.0% | 0 | $0.00523 | e154126 | 20261201-235852-calibration |
| 2026-12-02 00:03 | claude-haiku-5-5 | claude-sonnet-5-5 | 154 | 133 | 85.7% | 33.3% | 1.3% | 0 | $0.00320 | e154126 | 20261202-000349-calibration |
