"""Judge calibration: judge every eval email once and measure it (PLAN.md §6 v0.3, D47).

    python eval/calibrate_judge.py --dry-run          # cost estimate, no API call
    python eval/calibrate_judge.py --limit 10         # small paid trial
    python eval/calibrate_judge.py                    # full run
    python eval/calibrate_judge.py --from-records eval/results/<run>/predictions.jsonl  # $0

Results: eval/results/<timestamp>-calibration/ plus one row in
eval/results/calibration.md. The logic lives in triage/calibration.py.
"""

from __future__ import annotations

import sys

from triage.calibration import calibrate_main
from triage.providers import load_env

if __name__ == "__main__":
    load_env()  # .env only for real runs, never in tests
    sys.exit(calibrate_main(sys.argv[1:]))
