from __future__ import annotations

from pathlib import Path

from gpu_profiler.analyzer import analyze_trace, kernels_to_dataframe


def test_kernels_dataframe(base_trace: Path) -> None:
    metrics, _ = analyze_trace(base_trace)
    frame = kernels_to_dataframe(metrics)
    assert len(frame) == metrics.kernel_count
    assert list(frame.columns) == [
        "key",
        "name",
        "count",
        "total_ms",
        "mean_ms",
        "min_ms",
        "max_ms",
        "pct_gpu_time",
    ]
    assert frame["total_ms"].is_monotonic_decreasing