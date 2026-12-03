"""Baseline / trace manifests for reproducible CI comparisons."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .trace_parser import sha256_file
from .version import SCHEMA_VERSION


def _git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get("GIT_SHA")


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def create_manifest(
    trace_path: str | Path,
    *,
    metrics: dict[str, Any] | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    path = Path(trace_path)
    metrics = metrics or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "label": label or path.name,
        "trace": {
            "path": str(path),
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        },
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": _package_version("torch"),
            "gpu_ci_profiler": _package_version("gpu-ci-profiler"),
            "git_sha": _git_sha(),
        },
        "device": metrics.get("device_properties"),
        "summary": {
            "step_mean_ms": metrics.get("step_stats", {}).get("mean_ms"),
            "gpu_active_pct": metrics.get("gpu_active_pct"),
            "peak_vram_gb": metrics.get("peak_vram_gb"),
        },
    }


def write_manifest(
    trace_path: str | Path,
    output: str | Path,
    *,
    metrics: dict[str, Any] | None = None,
    label: str | None = None,
) -> Path:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(create_manifest(trace_path, metrics=metrics, label=label), indent=2),
        encoding="utf-8",
    )
    return destination