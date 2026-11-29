"""Tests for triage/dataset.py, plus checks on the real HVAC dataset."""

import json
from pathlib import Path

import pytest

from triage.dataset import (
    DatasetError,
    build_report,
    label_problems,
    load_dataset,
)
from triage.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
HVAC = load_taxonomy(ROOT / "taxonomies" / "hvac.yaml")
REAL_DATA = ROOT / "data" / "hvac" / "emails_synthetic.jsonl"


def row(**overrides) -> dict:
    data = {
        "id": "t-001",
        "subject": "No heat",
        "body": "Furnace stopped last night.",
        "from": "jane@example.com",
        "gold_category": "emergency",
        "gold_subtype": "no_heat",
        "gold_urgency": "high",
        "gold_secondary": [],
        "tags": [],
        "split": "eval",
        "source": "hand",
    }
    data.update(overrides)
    return data


def write(tmp_path: Path, *rows: dict) -> Path:
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


# --- Loading -------------------------------------------------------------------


def test_valid_row_loads(tmp_path):
    [email] = load_dataset(write(tmp_path, row()))
    assert email.sender == "jane@example.com"
    assert email.to_email_in("hvac_demo").body == "Furnace stopped last night."


def test_bad_lines_reported_with_line_numbers(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(row()) + "\n{not json\n" + json.dumps(row(split="test")) + "\n")
    with pytest.raises(DatasetError) as exc:
        load_dataset(path)
    assert ":2: invalid JSON" in str(exc.value)
    assert ":3: split" in str(exc.value)


def test_unknown_field_rejected(tmp_path):
    with pytest.raises(DatasetError, match="label"):
        load_dataset(write(tmp_path, row(label="emergency")))


# --- Label problems -------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"gold_category": "made_up"}, "unknown gold_category"),
        ({"gold_subtype": "invoice"}, "not in 'emergency'"),
        ({"gold_secondary": ["emergency"]}, "bad gold_secondary"),
        ({"gold_secondary": ["made_up"]}, "bad gold_secondary"),
        ({"tags": ["spicy"]}, "unknown tag"),
        ({"gold_signals": ["vip"]}, "unknown gold_signal"),
        ({"gold_signals": ["churn_risk"], "gold_urgency": "normal"}, "needs gold_urgency >= high"),
        ({"from": "jane@gmail.com"}, "sender must use"),
        (
            {"gold_category": "safety_hazard", "gold_subtype": "gas_smell", "gold_urgency": "high"},
            "critical",
        ),
    ],
)
def test_label_problems(tmp_path, overrides, fragment):
    emails = load_dataset(write(tmp_path, row(**overrides)))
    assert any(fragment in p for p in label_problems(emails, HVAC))


def test_duplicate_ids(tmp_path):
    emails = load_dataset(write(tmp_path, row(), row()))
    assert "duplicate id 't-001'" in label_problems(emails, HVAC)


def test_clean_rows_have_no_problems(tmp_path):
    assert label_problems(load_dataset(write(tmp_path, row())), HVAC) == []


# --- Report -----------------------------------------------------------------------


def test_report_counts_and_safety(tmp_path):
    emails = load_dataset(
        write(
            tmp_path,
            row(id="a", tags=["seasonal"]),
            row(
                id="b",
                gold_category="safety_hazard",
                gold_subtype="gas_smell",
                gold_urgency="critical",
                body="I smell gas in the kitchen",
            ),
            row(
                id="c",
                gold_category="safety_hazard",
                gold_subtype="gas_smell",
                gold_urgency="critical",
                body="something is not right with the furnace",  # rules cannot catch this
            ),
            row(
                id="d",
                gold_category="repair",
                gold_subtype="noise",
                body="no burning smell, just noise",
            ),
        )
    )
    report = build_report(emails, HVAC)
    assert report.total == 4
    assert report.per_category["safety_hazard"] == 2
    assert report.per_category["maintenance"] == 0  # every category listed
    assert report.per_tag == {"seasonal": 1}
    assert report.per_signal == {"churn_risk": 0}
    assert report.safety_missed == ["c"]
    assert report.safety_recall == 0.5
    assert report.false_alarms == ["d"]
    assert any("maintenance" in g for g in report.gaps())


# --- The real dataset (v0.1 "done when") ------------------------------------------


@pytest.fixture(scope="module")
def real():
    return load_dataset(REAL_DATA)


def test_real_dataset_has_no_label_problems(real):
    assert label_problems(real, HVAC) == []


def test_real_dataset_safety_recall_is_100_percent(real):
    report = build_report(real, HVAC)
    assert report.safety_total > 0
    assert report.safety_missed == [], f"safety rules missed: {report.safety_missed}"
