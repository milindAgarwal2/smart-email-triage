"""Generate synthetic labeled emails for review (PLAN.md §7.2).

    python eval/generate_synthetic.py plan     [--per-category 10]   # dry run: what + cost
    python eval/generate_synthetic.py generate [--per-category 10]   # calls the API
    python eval/generate_synthetic.py show     [--n 15]              # review candidates
    python eval/generate_synthetic.py merge    [--exclude cand-0003,cand-0017]

Same as `python cli.py gen-data ...`; the code is in triage/generation.py.
"""

from __future__ import annotations

import sys

from triage.generation import gen_main

if __name__ == "__main__":
    sys.exit(gen_main(sys.argv[1:]))
