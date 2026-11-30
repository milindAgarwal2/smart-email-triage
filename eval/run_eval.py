"""Score the pipeline on the eval split (PLAN.md §6 v0.2, §7.3).

    python eval/run_eval.py --rules-only        # $0 baseline, no API key
    python eval/run_eval.py --dry-run           # cost estimate, no API call
    python eval/run_eval.py --limit 10          # small paid trial
    python eval/run_eval.py [--few-shot]        # full run (zero-shot by default)

Results: eval/results/<timestamp>-<mode>/ plus one row in eval/results/summary.md.
The logic lives in triage/evaluation.py.
"""

from __future__ import annotations

import sys

from triage.evaluation import eval_main
from triage.providers import load_env

if __name__ == "__main__":
    load_env()  # .env only for real runs, never in tests
    sys.exit(eval_main(sys.argv[1:]))
