from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_profiler.sample import generate_synthetic_trace


def test_synthetic_deterministic(tmp_path: Path) -> None:
    first = generate_synthetic_trace(tmp_path / "a.json", steps=3, seed=5)
    second = generate_synthetic_trace(tmp_path / "b.json", steps=3, seed=5)
    assert first.read_bytes() == second.read_bytes()
    payload = json.loads(first.read_text())
    assert payload["traceEvents"]
    assert payload["schemaVersion"] == 1


def test_synthetic_regression_adds_kernel(tmp_path: Path) -> None:
    base = json.loads(
        generate_synthetic_trace(tmp_path / "base.json", steps=2).read_text()
    )
    cand = json.loads(
        generate_synthetic_trace(
            tmp_path / "cand.json", steps=2, regression=1.5
        ).read_text()
    )
    base_names = {event["name"] for event in base["traceEvents"]}
    cand_names = {event["name"] for event in cand["traceEvents"]}
    assert any("candidate::" in name for name in cand_names - base_names)


def test_synthetic_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate_synthetic_trace(tmp_path / "x.json", steps=0)
    with pytest.raises(ValueError):
        generate_synthetic_trace(tmp_path / "x.json", regression=0)


def test_torch_generator_requires_torch(tmp_path: Path) -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        from gpu_profiler.sample import generate_torch_trace

        with pytest.raises(RuntimeError, match="PyTorch is required"):
            generate_torch_trace(tmp_path / "x.json")
    else:
        pytest.skip("PyTorch is installed; real trace generation is covered manually")