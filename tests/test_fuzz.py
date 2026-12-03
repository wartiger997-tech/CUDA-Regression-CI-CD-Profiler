from __future__ import annotations

import contextlib
import random
from pathlib import Path

from gpu_profiler.errors import TraceParseError
from gpu_profiler.trace_parser import parse_trace


def test_parser_never_hangs_on_random_bytes(tmp_path: Path) -> None:
    rng = random.Random(1729)
    for index in range(40):
        path = tmp_path / f"fuzz-{index}.json"
        path.write_bytes(bytes(rng.randrange(256) for _ in range(rng.randrange(0, 240))))
        with contextlib.suppress(TraceParseError):
            parse_trace(path, prefer_ijson=False, compute_hash=False)


def test_parser_rejects_truncated_object(tmp_path: Path) -> None:
    path = tmp_path / "truncated.json"
    path.write_text('{"traceEvents": [{"name": "x", "ts": 1, "dur": 2', encoding="utf-8")
    try:
        parse_trace(path, prefer_ijson=False, compute_hash=False)
    except TraceParseError:  # noqa: SIM105
        pass
    else:
        raise AssertionError("expected TraceParseError")