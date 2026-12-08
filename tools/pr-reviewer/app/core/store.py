"""Persistence for review runs and the runtime model setting.

`Store` is the interface the rest of the app uses. `SQLiteStore` backs it
locally; on AWS a DynamoDB implementation of the same methods replaces it,
because Lambda has no durable local disk.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from app.core.schemas import ModelChoice, Run, RunEvent, RunSummary

_SUMMARY_FIELDS = tuple(RunSummary.model_fields)


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store(Protocol):
    def create_run(self, run: Run) -> None: ...
    def get_run(self, run_id: str) -> Run | None: ...
    def list_runs(self, limit: int = 50) -> list[RunSummary]: ...
    def update_run(self, run_id: str, **fields) -> None: ...
    def add_event(self, run_id: str, event: RunEvent) -> None: ...
    def delete_run(self, run_id: str) -> bool: ...
    def fail_unfinished_runs(self, reason: str) -> int: ...
    def get_model_choice(self) -> ModelChoice | None: ...
    def set_model_choice(self, choice: ModelChoice) -> None: ...


class SQLiteStore:
    """One JSON document per run. Small, single-process, good enough locally."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS runs ("
                " id TEXT PRIMARY KEY, created_at TEXT NOT NULL, doc TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    # --- runs ---------------------------------------------------------------------

    def create_run(self, run: Run) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO runs (id, created_at, doc) VALUES (?, ?, ?)",
                (run.id, run.created_at, run.model_dump_json()),
            )

    def get_run(self, run_id: str) -> Run | None:
        with self._lock:
            row = self._conn.execute("SELECT doc FROM runs WHERE id = ?", (run_id,)).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        summaries = []
        for (doc,) in rows:
            data = json.loads(doc)
            summaries.append(RunSummary(**{k: data.get(k) for k in _SUMMARY_FIELDS if k in data}))
        return summaries

    def update_run(self, run_id: str, **fields) -> None:
        self._mutate(run_id, lambda run: run.model_copy(update=fields))

    def add_event(self, run_id: str, event: RunEvent) -> None:
        self._mutate(run_id, lambda run: run.model_copy(update={"events": [*run.events, event]}))

    def delete_run(self, run_id: str) -> bool:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0

    def fail_unfinished_runs(self, reason: str) -> int:
        """Runs left queued or running by a previous process will never finish."""
        with self._lock:
            rows = self._conn.execute("SELECT id, doc FROM runs").fetchall()
        stale = [
            run_id for run_id, doc in rows if json.loads(doc)["status"] in ("queued", "running")
        ]
        for run_id in stale:
            self.update_run(run_id, status="failed", error=reason)
        return len(stale)

    def _mutate(self, run_id: str, change) -> None:
        with self._lock, self._conn:
            row = self._conn.execute("SELECT doc FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return  # deleted while running
            run = change(Run.model_validate_json(row[0]))
            run.updated_at = now_iso()
            # Validate the whole document, so a bad field fails here, not on read.
            doc = Run.model_validate(run.model_dump()).model_dump_json()
            self._conn.execute("UPDATE runs SET doc = ? WHERE id = ?", (doc, run_id))

    # --- settings -----------------------------------------------------------------

    def get_model_choice(self) -> ModelChoice | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = 'model_choice'"
            ).fetchone()
        return ModelChoice.model_validate_json(row[0]) if row else None

    def set_model_choice(self, choice: ModelChoice) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO settings (key, value) VALUES ('model_choice', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (choice.model_dump_json(),),
            )
