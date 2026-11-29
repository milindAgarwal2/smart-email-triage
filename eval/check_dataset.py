"""Validate a labeled dataset and print coverage + the safety check.

    make check-data
    python eval/check_dataset.py data/hvac/emails_synthetic.jsonl taxonomies/hvac.yaml

Exit code 1 if any line or label is invalid, or a safety email is missed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from triage.dataset import DatasetError, build_report, format_report, label_problems, load_dataset
from triage.taxonomy import TaxonomyError, load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "hvac" / "emails_synthetic.jsonl"
DEFAULT_TAXONOMY = ROOT / "taxonomies" / "hvac.yaml"


def main(data: Path, taxonomy_path: Path) -> int:
    try:
        taxonomy = load_taxonomy(taxonomy_path)
        emails = load_dataset(data)
    except (TaxonomyError, DatasetError) as err:
        print(err)
        return 1

    problems = label_problems(emails, taxonomy)
    for p in problems:
        print("PROBLEM:", p)

    report = build_report(emails, taxonomy)
    print(format_report(report))
    return 1 if problems or report.safety_missed else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(
        main(
            Path(args[0]) if len(args) > 0 else DEFAULT_DATA,
            Path(args[1]) if len(args) > 1 else DEFAULT_TAXONOMY,
        )
    )
