"""Checks that the PLAN.md §11 decision log follows its own rules."""

import importlib.util
import re
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "export_decisions", ROOT / "scripts" / "export_decisions.py"
)
export_decisions = importlib.util.module_from_spec(_spec)
sys.modules["export_decisions"] = export_decisions  # dataclasses need the module registered
_spec.loader.exec_module(export_decisions)


@pytest.fixture(scope="module")
def log():
    return export_decisions.parse_plan((ROOT / "PLAN.md").read_text(encoding="utf-8"))


def test_decision_ids_are_sequential(log):
    decisions, _ = log
    assert [d.id for d in decisions] == [f"D{i}" for i in range(1, len(decisions) + 1)]


def test_dates_are_iso(log):
    decisions, _ = log
    for d in decisions:
        date.fromisoformat(d.date)


def test_status_values(log):
    decisions, _ = log
    pattern = re.compile(r"^(active|active \(supersedes D\d+\)|superseded by D\d+)$")
    for d in decisions:
        assert pattern.match(d.status), f"{d.id}: bad status {d.status!r}"


def test_supersede_links_point_both_ways(log):
    decisions, _ = log
    by_id = {d.id: d for d in decisions}
    for d in decisions:
        m = re.match(r"superseded by (D\d+)", d.status)
        if m:
            newer = by_id.get(m[1])
            assert newer is not None, f"{d.id} superseded by missing {m[1]}"
            assert f"supersedes {d.id}" in newer.status, f"{m[1]} should say 'supersedes {d.id}'"


def test_question_ids_unique(log):
    _, questions = log
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))


def test_export_writes_workbook(log, tmp_path):
    from openpyxl import load_workbook

    out = tmp_path / "log.xlsx"
    decisions, questions = log
    export_decisions.build_workbook(decisions, questions).save(out)
    wb = load_workbook(out)
    assert wb.sheetnames == ["Decisions", "Open questions", "How to use"]
    assert wb["Decisions"].max_row == len(decisions) + 1
    assert "**" not in str(wb["Decisions"]["C2"].value)
