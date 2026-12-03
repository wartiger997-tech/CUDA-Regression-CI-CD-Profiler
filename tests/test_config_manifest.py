from __future__ import annotations

import json
from pathlib import Path

from gpu_profiler.advisor import AdvisorConfig
from gpu_profiler.manifest import create_manifest, write_manifest
from gpu_profiler.taxonomy import kernel_family


def test_kernel_family() -> None:
    assert kernel_family("void gemm::Kernel<64>") == "gemm"
    assert kernel_family("Memcpy HtoD") == "memcpy"
    assert kernel_family("void at::native::reduce_kernel") == "reduction"
    assert kernel_family("mystery") == "other"


def test_advisor_config_from_mapping() -> None:
    config = AdvisorConfig.from_mapping({"dataloader_pct": 1.5, "hotspot_pct": 40})
    assert config.dataloader_pct == 1.5
    assert config.hotspot_pct == 40


def test_manifest_roundtrip(base_trace: Path, tmp_path: Path) -> None:
    manifest = create_manifest(base_trace, label="baseline")
    assert manifest["label"] == "baseline"
    assert len(manifest["trace"]["sha256"]) == 64
    assert manifest["trace"]["size_bytes"] == base_trace.stat().st_size
    output = write_manifest(base_trace, tmp_path / "manifest.json", label="baseline")
    payload = json.loads(output.read_text())
    assert payload["trace"]["filename"] == base_trace.name
    assert "environment" in payload


def test_config_file_is_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"max_latency_increase_pct": 1.25}))
    from gpu_profiler.config import load_config

    assert load_config(path)["max_latency_increase_pct"] == 1.25