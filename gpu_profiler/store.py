"""SQLite-backed trace summary store.

The default API store is in-memory; set ``GPU_PROF_STORE_BACKEND=sqlite`` and
``GPU_PROF_STORE_PATH`` to persist summaries across restarts.  Rows expire by TTL
and the table is capped to ``max_entries`` (oldest evicted first).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

from .models import TraceSummary

logger = logging.getLogger(__name__)


class SQLiteTraceStore:
    def __init__(self, path: str | Path, ttl_seconds: int, max_entries: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(1, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_traces_expires ON traces(expires_at)")
        self._purge()

    def _purge(self) -> None:
        now = time.time()
        self._conn.execute("DELETE FROM traces WHERE expires_at <= ?", (now,))
        count = self._conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        if count > self.max_entries:
            self._conn.execute(
                """
                DELETE FROM traces WHERE id IN (
                    SELECT id FROM traces ORDER BY created_at ASC LIMIT ?
                )
                """,
                (count - self.max_entries,),
            )

    def put(self, summary: TraceSummary) -> None:
        now = time.time()
        with self._lock:
            self._purge()
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces
                    (id, filename, size_bytes, created_at, expires_at, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.id,
                    summary.filename,
                    summary.size_bytes,
                    now,
                    now + self.ttl_seconds,
                    summary.model_dump_json(),
                ),
            )

    def get(self, trace_id: str) -> TraceSummary | None:
        with self._lock:
            self._purge()
            row = self._conn.execute(
                "SELECT payload FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            return TraceSummary.model_validate_json(row[0])

    def list(self) -> list[TraceSummary]:
        with self._lock:
            self._purge()
            rows = self._conn.execute(
                "SELECT payload FROM traces ORDER BY created_at DESC"
            ).fetchall()
            return [TraceSummary.model_validate_json(row[0]) for row in rows]

    def delete(self, trace_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM traces WHERE id = ?", (trace_id,))
            return cursor.rowcount > 0

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return int(self._conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class InMemoryTraceStore:
    """Small compatibility wrapper with the same interface as the API store."""

    def __init__(self, ttl_seconds: int, max_entries: int):
        from .api import TraceStore

        self._store = TraceStore(ttl_seconds, max_entries)

    def put(self, summary: TraceSummary) -> None:
        self._store.put(summary)

    def get(self, trace_id: str) -> TraceSummary | None:
        return self._store.get(trace_id)

    def list(self) -> list[TraceSummary]:
        return self._store.list()

    def delete(self, trace_id: str) -> bool:
        return self._store.delete(trace_id)

    def __len__(self) -> int:
        return len(self._store)