"""Export the PLAN.md §11 decision log to an Excel file.

PLAN.md is the source of truth (plain text: readable diffs in git, and every
Claude session reads it). The spreadsheet is a generated view for browsing,
filtering and sorting. Edit PLAN.md, then run:

    make decisions            # -> docs/decision_log.xlsx
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.worksheet import Worksheet

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "PLAN.md"
OUT = ROOT / "docs" / "decision_log.xlsx"

DECISIONS_HEADING = "## 11. Decision log"
QUESTIONS_HEADING = "### Open questions"

DECISION_COLUMNS = ["#", "Date", "Decision", "Why", "Status", "Features", "Where"]
QUESTION_COLUMNS = ["#", "Question", "Current plan", "Decide in", "Status"]


@dataclass(frozen=True)
class Decision:
    id: str
    date: str
    decision: str
    why: str
    status: str
    features: str
    where: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    plan: str
    decide_in: str
    status: str


# ---------------------------------------------------------------------------
# Parsing PLAN.md
# ---------------------------------------------------------------------------


def _section(text: str, heading: str, stop: str) -> str:
    start = text.index(heading)
    end = text.find(stop, start + len(heading))
    return text[start : end if end != -1 else len(text)]


def _table_rows(section: str, id_prefix: str, n_cols: int) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        if not re.match(rf"^\| {id_prefix}\d+ \|", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) != n_cols:
            raise ValueError(f"expected {n_cols} columns, got {len(cells)}: {line[:80]}")
        rows.append(cells)
    return rows


def parse_plan(text: str) -> tuple[list[Decision], list[Question]]:
    decisions_part = _section(text, DECISIONS_HEADING, QUESTIONS_HEADING)
    questions_part = _section(text, QUESTIONS_HEADING, "\n## ")
    decisions = [Decision(*r) for r in _table_rows(decisions_part, "D", len(DECISION_COLUMNS))]
    questions = [Question(*r) for r in _table_rows(questions_part, "Q", len(QUESTION_COLUMNS))]
    return decisions, questions


def plain(markdown: str) -> str:
    """Drop markdown bold/backticks for spreadsheet cells."""
    return markdown.replace("**", "").replace("`", "")


# ---------------------------------------------------------------------------
# Writing the workbook
# ---------------------------------------------------------------------------

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
ACTIVE_FILL = PatternFill("solid", fgColor="E2EFDA")
SUPERSEDED_FILL = PatternFill("solid", fgColor="EDEDED")
OPEN_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP_TOP = Alignment(wrap_text=True, vertical="top")


def _header(ws: Worksheet, columns: list[str], widths: list[int]) -> None:
    ws.append(columns)
    for col, width in enumerate(widths, start=1):
        cell = ws.cell(row=1, column=col)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center")
        cell.border = BORDER
        ws.column_dimensions[cell.column_letter].width = width
    ws.freeze_panes = "A2"


def _style_row(ws: Worksheet, row: int, n_cols: int, fill: PatternFill | None, grey: bool) -> None:
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = Font(name=FONT, color="7F7F7F" if grey else "000000")
        cell.alignment = WRAP_TOP
        cell.border = BORDER
        if fill is not None:
            cell.fill = fill


def build_workbook(decisions: list[Decision], questions: list[Question]) -> Workbook:
    wb = Workbook()

    # --- Decisions ---
    ws = wb.active
    ws.title = "Decisions"
    _header(ws, DECISION_COLUMNS, [7, 12, 60, 45, 24, 20, 40])
    for d in decisions:
        ws.append(
            [
                d.id,
                date.fromisoformat(d.date),
                plain(d.decision),
                plain(d.why),
                d.status,
                d.features,
                plain(d.where),
            ]
        )
        row = ws.max_row
        superseded = d.status.startswith("superseded")
        _style_row(
            ws, row, len(DECISION_COLUMNS), SUPERSEDED_FILL if superseded else None, superseded
        )
        ws.cell(row=row, column=2).number_format = "yyyy-mm-dd"
        if not superseded:
            ws.cell(row=row, column=5).fill = ACTIVE_FILL
    ws.auto_filter.ref = f"A1:G{ws.max_row}"

    # --- Open questions ---
    wq = wb.create_sheet("Open questions")
    _header(wq, QUESTION_COLUMNS, [6, 60, 40, 18, 18])
    for q in questions:
        wq.append([q.id, plain(q.question), plain(q.plan), q.decide_in, q.status])
        row = wq.max_row
        _style_row(wq, row, len(QUESTION_COLUMNS), None, False)
        if q.status == "open":
            wq.cell(row=row, column=5).fill = OPEN_FILL
    wq.auto_filter.ref = f"A1:E{wq.max_row}"

    # --- How to use ---
    wh = wb.create_sheet("How to use")
    wh.column_dimensions["A"].width = 26
    wh.column_dimensions["B"].width = 90
    lines = [
        ("Source of truth", "PLAN.md §11. This file is generated by `make decisions`."),
        ("", "Edit PLAN.md (or ask Claude to), then regenerate. Edits made here are lost."),
        (
            "Changing a decision",
            "Never rewrite or delete a row. Add a new row and set the old row's",
        ),
        ("", "Status to 'superseded by Dxx'; the new row says 'active (supersedes Dxx)'."),
        ("Finding the code", "Commit messages mention decision ids: git log --grep=D19"),
        ("Columns", "Features = PLAN.md §2A feature ids. Where = files the decision affects."),
        ("", ""),
        ("Summary", ""),
        ("Decisions (total)", "=COUNTA(Decisions!A2:A1000)"),
        ("Active", '=COUNTIF(Decisions!E2:E1000,"active*")'),
        ("Superseded", '=COUNTIF(Decisions!E2:E1000,"superseded*")'),
        ("Open questions", "=COUNTIF('Open questions'!E2:E1000,\"open\")"),
    ]
    for label, value in lines:
        wh.append([label, value])
        row = wh.max_row
        wh.cell(row=row, column=1).font = Font(name=FONT, bold=bool(label))
        wh.cell(row=row, column=2).font = Font(name=FONT)
        wh.cell(row=row, column=2).alignment = Alignment(horizontal="left")

    # Summary cells are formulas; make Excel compute them when the file opens.
    wb.calculation.fullCalcOnLoad = True
    return wb


def main(out: Path = OUT) -> None:
    decisions, questions = parse_plan(PLAN.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    build_workbook(decisions, questions).save(out)
    print(f"wrote {out.relative_to(ROOT)}: {len(decisions)} decisions, {len(questions)} questions")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
