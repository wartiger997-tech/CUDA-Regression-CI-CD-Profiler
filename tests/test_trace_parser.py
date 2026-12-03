from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from gpu_profiler.analyzer import intersection_length, union_length
from gpu_profiler.errors import TraceParseError, TraceTooLargeError
from gpu_profiler.trace_parser import parse_trace
from tests.conftest import write_trace, write_trace_gz


def _event(name: str, cat: str, ts: float, dur: float, **kwargs):
    event = {"name": name, "cat": cat, "ph": "X", "ts": ts, "dur": dur, "pid": 1, "tid": 1}
    event.update(kwargs)
    return event


def test_parse_synthetic_trace(base_trace: Path) -> None:
    data = parse_trace(base_trace, prefer_ijson=False)
    assert data.event_count > 20
    assert data.min_ts is not None and data.max_ts is not None
    assert data.kernel_totals
    assert data.gpu_intervals
    assert data.memory_samples
    assert data.step_intervals
    assert data.metadata.get("schema_version") == 1


def test_parse_with_ijson_and_fallback_match(base_trace: Path) -> None:
    with_ijson = parse_trace(base_trace, prefer_ijson=True)
    fallback = parse_trace(base_trace, prefer_ijson=False)
    assert with_ijson.event_count == fallback.event_count
    assert set(with_ijson.kernel_totals) == set(fallback.kernel_totals)
    assert len(with_ijson.memory_samples) == len(fallback.memory_samples)


def test_parse_bare_array(tmp_path: Path) -> None:
    events = [_event("k", "kernel", 10, 100), _event("op", "cpu_op", 0, 50)]
    path = tmp_path / "array.json"
    path.write_text(json.dumps(events), encoding="utf-8")
    data = parse_trace(path, prefer_ijson=False)
    assert data.event_count == 2
    assert data.kernel_totals["k"][0] == 1


def test_parse_gzip(tmp_path: Path) -> None:
    events = [_event("k", "kernel", 10, 100)]
    path = write_trace_gz(tmp_path / "trace.json.gz", events)
    data = parse_trace(path, prefer_ijson=False)
    assert data.event_count == 1
    assert data.kernel_totals["k"][1] == 100


def test_parse_escaped_strings_and_braces(tmp_path: Path) -> None:
    name = 'kernel "quoted" {brace} \\ slash'
    events = [_event(name, "kernel", 1, 2, args={"note": "a } b ] c"})]
    path = write_trace(tmp_path / "escape.json", events)
    data = parse_trace(path, prefer_ijson=False)
    assert name in data.kernel_totals


def test_parse_malformed_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"traceEvents": [{"name": "x", "ts": 1, "dur": 2},]}', encoding="utf-8")
    with pytest.raises(TraceParseError):
        parse_trace(path, prefer_ijson=False)


def test_parse_missing_trace_events(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    path.write_text('{"schemaVersion": 1}', encoding="utf-8")
    with pytest.raises(TraceParseError):
        parse_trace(path, prefer_ijson=False)


def test_parse_missing_file(tmp_path: Path) -> None:
    with pytest.raises(TraceParseError):
        parse_trace(tmp_path / "nope.json")


def test_parse_size_limit(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "small.json", [_event("k", "kernel", 0, 1)])
    with pytest.raises(TraceTooLargeError):
        parse_trace(path, max_file_bytes=1)


def test_parse_many_events(tmp_path: Path) -> None:
    events = []
    ts = 0.0
    for index in range(20_000):
        events.append(_event(f"k{index % 50}", "kernel", ts, 5, args={"stream": 7}))
        ts += 5
    path = write_trace(tmp_path / "many.json", events)
    data = parse_trace(path, prefer_ijson=False, max_timeline_events=100)
    assert data.event_count == 20_000
    assert len(data.kernel_totals) == 50
    assert len(data.timeline) <= 100


def test_union_and_intersection() -> None:
    a = [(0, 10), (5, 15), (20, 25)]
    assert union_length(a) == 20
    b = [(5, 8), (12, 22)]
    assert intersection_length(a, b) == 3 + 5
    assert union_length([]) == 0
    assert intersection_length([], a) == 0


def test_gzip_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "x.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"traceEvents": []}, handle)
    with pytest.raises(TraceParseError):
        parse_trace(path, prefer_ijson=False)