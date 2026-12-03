from __future__ import annotations

import time
from pathlib import Path

from gpu_profiler.analyzer import analyze_trace
from gpu_profiler.models import TraceSummary
from gpu_profiler.store import SQLiteTraceStore


def _summary(trace: Path, trace_id: str) -> TraceSummary:
    metrics, advisor = analyze_trace(trace)
    return TraceSummary(
        id=trace_id,
        filename=trace.name,
        size_bytes=trace.stat().st_size,
        created_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        metrics=metrics,
        advisor=advisor,
    )


def test_sqlite_store_bounded(tmp_path: Path, base_trace: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "traces.sqlite3", ttl_seconds=60, max_entries=2)
    store.put(_summary(base_trace, "a"))
    store.put(_summary(base_trace, "b"))
    store.put(_summary(base_trace, "c"))
    assert len(store) == 2
    assert store.get("a") is None
    assert store.get("c") is not None
    assert {item.id for item in store.list()} == {"b", "c"}
    assert store.delete("b") is True
    assert store.get("b") is None
    store.close()


def test_sqlite_store_ttl(tmp_path: Path, base_trace: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "ttl.sqlite3", ttl_seconds=1, max_entries=5)
    store.put(_summary(base_trace, "a"))
    time.sleep(1.1)
    assert store.get("a") is None
    store.close()