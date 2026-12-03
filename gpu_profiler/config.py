"""Runtime configuration loading and merging.

Config files are JSON objects with the same keys accepted by
``GateConfig.from_mapping`` and ``AdvisorConfig.from_mapping``.  CLI flags always
win over config-file values.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .errors import ConfigurationError


def load_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigurationError(f"config file does not exist: {config_path}")
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"invalid JSON config {config_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError("config root must be a JSON object")
    return payload


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def env_overrides() -> dict[str, Any]:
    """Environment variables are the lowest-priority explicit overrides."""

    result: dict[str, Any] = {}
    mapping = {
        "GPU_PROF_MAX_LATENCY_INCREASE_PCT": "max_latency_increase_pct",
        "GPU_PROF_MAX_VRAM_INCREASE_PCT": "max_vram_increase_pct",
        "GPU_PROF_MAX_KERNEL_REGRESSION_PCT": "max_kernel_regression_pct",
        "GPU_PROF_FAIL_ON": "fail_on",
    }
    for env_name, key in mapping.items():
        value = os.environ.get(env_name)
        if value is not None:
            result[key] = value
    return result