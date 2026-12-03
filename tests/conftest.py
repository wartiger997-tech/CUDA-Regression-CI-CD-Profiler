"""Shared test fixtures and trace helpers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from gpu_profiler.sample import generate_synthetic_trace


def write_trace(path: Path, events: list[dict[str, Any]], **metadata: Any) -> Path:
    payload: dict[str, Any] = {"schemaVersion": 1, "traceEvents": events}
    payload.update(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_trace_gz(path: Path, events: list[dict[str, Any]], **metadata: Any) -> Path:
    payload: dict[str, Any] = {"schemaVersion": 1, "traceEvents": events}
    payload.update(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


@pytest.fixture()
def base_trace(tmp_path: Path) -> Path:
    return generate_synthetic_trace(tmp_path / "base.json", steps=6, regression=1.0)


@pytest.fixture()
def candidate_trace(tmp_path: Path) -> Path:
    return generate_synthetic_trace(
        tmp_path / "candidate.json", steps=6, regression=1.25, seed=11
    )


@pytest.fixture()
def improved_trace(tmp_path: Path) -> Path:
    return generate_synthetic_trace(
        tmp_path / "improved.json", steps=6, regression=0.8, seed=7
    )