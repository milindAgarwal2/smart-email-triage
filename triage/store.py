"""The decision log: one SQLite row per triage decision (PLAN.md §4.11; F-28, D38).

    store = DecisionStore(default_db_path())   # data/triage.db, or $TRIAGE_DB
    store.save(decision)                       # True, or False (logged) on any error
    store.get(tenant_id, decision_id)          # Decision | None
    store.latest_for_message(tenant_id, msg)   # Decision | None
    store.list(tenant_id, limit=50)            # newest first

- Each row keeps a few plain columns for queries, plus the full Decision as
  JSON, so `get()` returns exactly what was saved.
- The email's subject and body are not stored. The Decision does carry the
  classifier's `extracted` fields and each signal's short `evidence` quote.
- Every read needs a tenant_id, so one business can never read another's
  rows, even with a guessed decision_id (hard rule #5).
- `save()` never raises: a broken or locked database is logged and returns
  False. The email still gets its decision; only the log entry is lost
  (hard rule #4).
- The pipeline does not save; its callers (CLI, API) do.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from triage.schemas import Decision

log = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/triage.db")

# Bump when the table layout changes; a database from a newer version is refused.
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id      TEXT PRIMARY KEY,
    tenant_id        TEXT NOT NULL,
    message_id       TEXT,
    taxonomy_version INTEGER NOT NULL,
    category         TEXT NOT NULL,
    subtype          TEXT,
    urgency          TEXT NOT NULL,
    decided_by       TEXT NOT NULL,
    needs_human      INTEGER NOT NULL,   -- 0 or 1
    confidence       REAL,
    cost_usd         REAL,
    latency_ms       INTEGER NOT NULL,
    created_at       TEXT NOT NULL,      -- UTC, ISO 8601
    decision_json    TEXT NOT NULL       -- the full Decision
);
CREATE INDEX IF NOT EXISTS idx_decisions_tenant_message
    ON decisions (tenant_id, message_id);
"""


class StoreError(Exception):
    """The database cannot be used (e.g. it was written by a newer version)."""


def default_db_path() -> Path:
    """`$TRIAGE_DB` if set, else data/triage.db."""
    value = os.environ.get("TRIAGE_DB", "").strip()
    return Path(value) if value else DEFAULT_DB_PATH


class DecisionStore:
    def __init__(self, path: str | Path) -> None:
        # Nothing is opened here, so creating a store never fails.
        self.path = Path(path)

    # --- connection ---------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """Open the database, creating the folder and table on first use."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise StoreError(
                    f"{self.path} has schema version {version}; this code knows "
                    f"up to {SCHEMA_VERSION}"
                )
            if version < SCHEMA_VERSION:
                conn.executescript(_SCHEMA)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except Exception:
            conn.close()
            raise
        return conn

    # --- write --------------------------------------------------------------

    def save(self, decision: Decision) -> bool:
        """Append one decision. Returns False (and logs) instead of raising."""
        try:
            conn = self._connect()
            try:
                with conn:  # commits on success, rolls back on error
                    conn.execute(
                        "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            decision.decision_id,
                            decision.tenant_id,
                            decision.message_id,
                            decision.taxonomy_version,
                            decision.category,
                            decision.subtype,
                            decision.urgency.value,
                            decision.decided_by.value,
                            int(decision.needs_human),
                            decision.confidence,
                            decision.cost_usd,
                            decision.latency_ms,
                            datetime.now(UTC).isoformat(),
                            decision.model_dump_json(),
                        ),
                    )
            finally:
                conn.close()
        except Exception as err:  # never crash the caller (hard rule #4)
            log.error(
                "could not save decision %s to %s: %s: %s",
                decision.decision_id,
                self.path,
                type(err).__name__,
                err,
            )
            return False
        return True

    # --- read (always scoped to one tenant) ---------------------------------

    def _query(self, sql: str, params: tuple[object, ...]) -> list[Decision]:
        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()
        return [Decision.model_validate_json(row[0]) for row in rows]

    def get(self, tenant_id: str, decision_id: str) -> Decision | None:
        found = self._query(
            "SELECT decision_json FROM decisions WHERE tenant_id = ? AND decision_id = ?",
            (tenant_id, decision_id),
        )
        return found[0] if found else None

    def latest_for_message(self, tenant_id: str, message_id: str) -> Decision | None:
        # rowid grows with every insert, so the highest one is the newest.
        found = self._query(
            "SELECT decision_json FROM decisions WHERE tenant_id = ? AND message_id = ?"
            " ORDER BY rowid DESC LIMIT 1",
            (tenant_id, message_id),
        )
        return found[0] if found else None

    def list(self, tenant_id: str, limit: int = 50) -> list[Decision]:
        return self._query(
            "SELECT decision_json FROM decisions WHERE tenant_id = ? ORDER BY rowid DESC LIMIT ?",
            (tenant_id, limit),
        )
