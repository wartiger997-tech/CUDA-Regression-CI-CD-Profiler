"""Weighted regression severity score (0–100).

The score is deterministic and intentionally simple enough to explain in a PR
comment.  It combines the four metrics that matter most for a regression gate:

* 40% relative latency increase,
* 25% relative peak-VRAM increase,
* 25% kernel-time regression (relative + count),
* 10% CPU-idle bubble increase.

Each component is clamped to 0–100 before weighting.
"""

from __future__ import annotations

from typing import Any

from .models import KernelDelta, TraceMetrics


def _pct_change(baseline: float | None, candidate: float | None) -> float:
    if baseline is None or candidate is None or abs(baseline) < 1e-9:
        return 0.0
    return (candidate - baseline) / abs(baseline) * 100.0


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def severity_label(score: float) -> str:
    if score <= 0:
        return "none"
    if score < 10:
        return "minimal"
    if score < 30:
        return "low"
    if score < 60:
        return "moderate"
    if score < 80:
        return "high"
    return "critical"


def compute_severity(
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    kernel_deltas: list[KernelDelta] | None = None,
) -> dict[str, Any]:
    kernel_deltas = kernel_deltas or []
    latency_pct = max(0.0, _pct_change(baseline.step_stats.mean_ms, candidate.step_stats.mean_ms))
    vram_pct = max(0.0, _pct_change(baseline.peak_vram_gb, candidate.peak_vram_gb))
    idle_delta = max(0.0, candidate.cpu_idle_bubble_pct - baseline.cpu_idle_bubble_pct)

    regressions = [
        item
        for item in kernel_deltas
        if item.status in {"regression", "new"} and item.delta_ms > 0
    ]
    kernel_delta_ms = sum(item.delta_ms for item in regressions)
    kernel_ratio = (
        kernel_delta_ms / candidate.total_kernel_ms * 100.0
        if candidate.total_kernel_ms > 0
        else 0.0
    )

    components = {
        "latency": round(_clamp(latency_pct * 4.0), 2),
        "vram": round(_clamp(vram_pct * 3.0), 2),
        "kernel": round(_clamp(kernel_ratio * 2.0 + len(regressions) * 5.0), 2),
        "cpu_idle": round(_clamp(idle_delta * 2.0), 2),
    }
    score = round(
        0.40 * components["latency"]
        + 0.25 * components["vram"]
        + 0.25 * components["kernel"]
        + 0.10 * components["cpu_idle"],
        1,
    )
    return {
        "score": score,
        "label": severity_label(score),
        "components": components,
        "kernel_regression_ms": round(kernel_delta_ms, 3),
        "kernel_regression_count": len(regressions),
    }