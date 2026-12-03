"""Deterministic metric extraction from :class:`RawTraceData`.

Definitions (documented in the README and used by the CI gate)
--------------------------------------------------------------
Step time
    ``ProfilerStep#N`` annotation duration when present; otherwise the full
    trace span.  Mean, median, p90, p99, min and max are reported.
GPU Active %
    Union length of all GPU kernel / memcpy / memset intervals divided by the
    trace span.  Overlapping kernels on different streams count once.
CPU Idle Bubble %
    ``100 * (1 - |CPU busy intervals intersect step intervals| / |step intervals|)``.
    CPU busy = ``cpu_op``, ``cuda_runtime``, ``python_function`` and ``fwdbwd``
    events.  ``user_annotation`` events (ProfilerStep, DataLoader markers) are
    excluded so a DataLoader stall correctly appears as a bubble.
Peak VRAM
    Maximum ``Total Allocated`` (or ``Allocated``) value from PyTorch memory
    snapshots, reported in GiB (labelled GB for compatibility with nvidia-smi).
Fragmentation
    ``max((reserved - allocated) / reserved) * 100`` over memory snapshots.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .models import (
    AdvisorReport,
    KernelStat,
    StepStats,
    TimelineEvent,
    TraceMetrics,
)
from .taxonomy import kernel_family
from .trace_parser import RawTraceData, parse_trace

logger = logging.getLogger(__name__)

GIB = 1024.0**3


# ---------------------------------------------------------------------------
# Interval math
# ---------------------------------------------------------------------------


def _sorted_intervals(intervals: list[tuple[float, float]]) -> np.ndarray:
    if not intervals:
        return np.empty((0, 2), dtype=np.float64)
    arr = np.asarray(intervals, dtype=np.float64)
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    arr[:, 1] = np.maximum(arr[:, 1], arr[:, 0])
    order = np.argsort(arr[:, 0], kind="mergesort")
    return arr[order]


def union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by the union of *intervals* (microseconds).

    Vectorised: sort by start, then each interval contributes only the part that
    extends beyond the maximum end seen so far.
    """

    arr = _sorted_intervals(intervals)
    if arr.size == 0:
        return 0.0
    starts = arr[:, 0]
    ends = arr[:, 1]
    max_end = np.maximum.accumulate(ends)
    previous = np.empty_like(max_end)
    previous[0] = starts[0]
    previous[1:] = max_end[:-1]
    contribution = np.maximum(0.0, ends - np.maximum(starts, previous))
    return max(float(contribution.sum()), 0.0)


def intersection_length(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    """Length of the intersection of two interval sets (microseconds).

    Uses a vectorised sweep over all interval boundaries: at each segment the
    coverage count of A and B is obtained with ``searchsorted``.
    """

    arr_a = _sorted_intervals(a)
    arr_b = _sorted_intervals(b)
    if arr_a.size == 0 or arr_b.size == 0:
        return 0.0
    points = np.unique(
        np.concatenate([arr_a[:, 0], arr_a[:, 1], arr_b[:, 0], arr_b[:, 1]])
    )
    if points.size < 2:
        return 0.0
    midpoints = (points[:-1] + points[1:]) / 2.0
    starts_a, ends_a = arr_a[:, 0], arr_a[:, 1]
    starts_b, ends_b = arr_b[:, 0], arr_b[:, 1]
    count_a = np.searchsorted(starts_a, midpoints, side="right") - np.searchsorted(
        ends_a, midpoints, side="left"
    )
    count_b = np.searchsorted(starts_b, midpoints, side="right") - np.searchsorted(
        ends_b, midpoints, side="left"
    )
    overlap = (count_a > 0) & (count_b > 0)
    return float(np.diff(points)[overlap].sum())


def _percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, q, method="linear"))


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _aggregate_map(
    source: dict[str, dict[str, float]],
) -> list[tuple[str, dict[str, float]]]:
    return sorted(
        source.items(),
        key=lambda item: (-float(item[1].get("total", 0.0)), item[0]),
    )


def _top_names(source: dict[str, dict[str, float]], n: int = 5) -> list[str]:
    return [name for name, _ in _aggregate_map(source)[:n]]


def _build_step_stats(data: RawTraceData, span_ms: float) -> StepStats:
    durations = np.asarray(
        [max(0.0, end - start) for start, end in data.step_intervals], dtype=np.float64
    ) / 1000.0
    if durations.size == 0:
        durations = np.asarray([max(span_ms, 0.0)], dtype=np.float64)
        source = "trace_span"
    else:
        source = "profiler_step"
    total = float(durations.sum())
    return StepStats(
        count=int(durations.size),
        total_ms=total,
        mean_ms=float(durations.mean()) if durations.size else 0.0,
        median_ms=_percentile(durations, 50),
        p90_ms=_percentile(durations, 90),
        p99_ms=_percentile(durations, 99),
        min_ms=float(durations.min()) if durations.size else 0.0,
        max_ms=float(durations.max()) if durations.size else 0.0,
        source=source,
    )


def _build_kernels(data: RawTraceData, gpu_busy_us: float) -> tuple[float, list[KernelStat]]:
    kernels: list[KernelStat] = []
    total_ms = 0.0
    count = 0
    for name, values in data.kernel_totals.items():
        n, total_us, min_us, max_us = values[:4]
        total_ms += total_us / 1000.0
        count += int(n)
        kernels.append(
            KernelStat(
                name=data.kernel_display.get(name, name),
                key=name,
                family=kernel_family(data.kernel_display.get(name, name)),
                count=int(n),
                total_ms=total_us / 1000.0,
                mean_ms=(total_us / n / 1000.0) if n else 0.0,
                min_ms=min_us / 1000.0,
                max_ms=max_us / 1000.0,
                pct_gpu_time=(total_us / gpu_busy_us * 100.0) if gpu_busy_us > 0 else 0.0,
            )
        )
    kernels.sort(key=lambda k: (-k.total_ms, k.name))
    return total_ms, kernels


def _fragmentation(data: RawTraceData) -> tuple[float | None, float | None]:
    if not data.memory_samples:
        return None, None
    samples = sorted(data.memory_samples, key=lambda item: item[0])
    ratios: list[float] = []
    for _, allocated, reserved, _device in samples:
        if reserved and reserved > 0:
            ratios.append(max(0.0, (reserved - allocated) / reserved * 100.0))
    if not ratios:
        return None, None
    max_ratio = max(ratios)
    max_spike = 0.0
    for previous, current in zip(ratios, ratios[1:], strict=False):
        max_spike = max(max_spike, current - previous)
    return float(max_ratio), float(max_spike)


def _memcpy_metrics(data: RawTraceData) -> dict[str, float | int]:
    total = sum(float(entry.get("total", 0.0)) for entry in data.memcpy.values())
    count = sum(int(entry.get("count", 0)) for entry in data.memcpy.values())
    total_bytes = sum(float(entry.get("bytes", 0.0)) for entry in data.memcpy.values())
    h2d = data.memcpy.get("h2d", {})
    dtoh = data.memcpy.get("dtoh", {})
    dtod = data.memcpy.get("dtod", {})
    return {
        "memcpy_total_ms": total / 1000.0,
        "memcpy_count": count,
        "h2d_ms": float(h2d.get("total", 0.0)) / 1000.0,
        "dtoh_ms": float(dtoh.get("total", 0.0)) / 1000.0,
        "dtod_ms": float(dtod.get("total", 0.0)) / 1000.0,
        "h2d_count": int(h2d.get("count", 0)),
        "dtoh_count": int(dtoh.get("count", 0)),
        "dtod_count": int(dtod.get("count", 0)),
        "memcpy_bytes": total_bytes,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_raw(
    data: RawTraceData,
    *,
    trace_name: str | None = None,
    max_timeline_events: int = 4000,
    advisor_config=None,
) -> tuple[TraceMetrics, AdvisorReport]:
    """Convert raw aggregates into :class:`TraceMetrics` (advisor added later)."""

    from .advisor import build_advisor_report  # local import avoids a cycle

    if data.min_ts is None or data.max_ts is None:
        span_us = 0.0
        start_ts = 0.0
    else:
        start_ts = float(data.min_ts)
        span_us = max(0.0, float(data.max_ts) - start_ts)
    span_ms = span_us / 1000.0

    gpu_busy_us = union_length(data.gpu_intervals)
    cpu_busy_us = union_length(data.cpu_intervals)
    step_union_us = union_length(data.step_intervals)
    if step_union_us > 0:
        cpu_in_steps_us = intersection_length(data.cpu_intervals, data.step_intervals)
        idle_pct = 100.0 * (1.0 - cpu_in_steps_us / step_union_us)
    elif span_us > 0:
        idle_pct = 100.0 * (1.0 - cpu_busy_us / span_us)
    else:
        idle_pct = 100.0
    idle_pct = min(100.0, max(0.0, idle_pct))

    gpu_active_pct = (gpu_busy_us / span_us * 100.0) if span_us > 0 else 0.0
    gpu_active_pct = min(100.0, max(0.0, gpu_active_pct))

    step_stats = _build_step_stats(data, span_ms)
    total_kernel_ms, kernels = _build_kernels(data, gpu_busy_us)
    fragmentation_pct, fragmentation_spike_pp = _fragmentation(data)
    memcpy = _memcpy_metrics(data)
    memcpy_bandwidth = (
        float(memcpy["memcpy_bytes"]) / (float(memcpy["memcpy_total_ms"]) / 1000.0) / (1024**3)
        if float(memcpy["memcpy_total_ms"]) > 0
        else 0.0
    )

    sync_total = sum(float(entry.get("total", 0.0)) for entry in data.sync.values())
    sync_count = sum(int(entry.get("count", 0)) for entry in data.sync.values())
    dataloader_total = sum(float(entry.get("total", 0.0)) for entry in data.dataloader.values())
    dataloader_count = sum(int(entry.get("count", 0)) for entry in data.dataloader.values())
    dataloader_max = max(
        (float(entry.get("max", 0.0)) for entry in data.dataloader.values()), default=0.0
    )

    warnings: list[str] = []
    if step_stats.source == "trace_span":
        warnings.append(
            "No ProfilerStep annotations found; using the full trace span as one step."
        )
    if not data.gpu_intervals:
        warnings.append("No GPU kernel/memcpy/memset intervals found (CPU-only trace?).")
    if not data.memory_samples:
        warnings.append("No PyTorch memory snapshots found; peak VRAM is unavailable.")
    if data.parse_error_count:
        warnings.append(f"{data.parse_error_count} malformed event(s) were skipped.")
    if span_us <= 0:
        warnings.append("Trace span is zero; percentage metrics are not meaningful.")

    metadata = data.metadata or {}
    resolved_name = (
        trace_name
        or metadata.get("trace_name")
        or metadata.get("producer")
        or "trace"
    )

    metrics = TraceMetrics(
        trace_name=str(resolved_name),
        schema_version=metadata.get("schema_version"),
        distributed_info=metadata.get("distributed_info"),
        device_properties=metadata.get("device_properties"),
        event_count=data.event_count,
        parse_error_count=data.parse_error_count,
        parse_errors=list(data.parse_errors),
        trace_sha256=data.trace_sha256,
        file_size_bytes=data.file_size_bytes,
        trace_start_ts=start_ts,
        trace_span_ms=span_ms,
        step_stats=step_stats,
        gpu_active_pct=gpu_active_pct,
        gpu_busy_ms=gpu_busy_us / 1000.0,
        cpu_idle_bubble_pct=idle_pct,
        cpu_busy_ms=cpu_busy_us / 1000.0,
        peak_vram_gb=(data.peak_allocated_bytes / GIB) if data.peak_allocated_bytes > 0 else None,
        peak_reserved_gb=(data.peak_reserved_bytes / GIB) if data.peak_reserved_bytes > 0 else None,
        fragmentation_pct=fragmentation_pct,
        fragmentation_spike_pp=fragmentation_spike_pp,
        total_kernel_ms=total_kernel_ms,
        kernel_count=len(kernels),
        kernels=kernels,
        throughput_steps_per_s=(
            step_stats.count / (span_ms / 1000.0) if span_ms > 0 else 0.0
        ),
        gpu_efficiency_pct=(
            total_kernel_ms / step_stats.total_ms * 100.0 if step_stats.total_ms > 0 else 0.0
        ),
        memcpy_total_ms=float(memcpy["memcpy_total_ms"]),
        h2d_ms=float(memcpy["h2d_ms"]),
        dtoh_ms=float(memcpy["dtoh_ms"]),
        dtod_ms=float(memcpy["dtod_ms"]),
        memcpy_count=int(memcpy["memcpy_count"]),
        h2d_count=int(memcpy["h2d_count"]),
        dtoh_count=int(memcpy["dtoh_count"]),
        dtod_count=int(memcpy["dtod_count"]),
        memcpy_bytes=float(memcpy["memcpy_bytes"]),
        memcpy_bandwidth_gbps=memcpy_bandwidth,
        sync_ms=sync_total / 1000.0,
        sync_count=sync_count,
        sync_top_names=_top_names(data.sync),
        dataloader_ms=dataloader_total / 1000.0,
        dataloader_count=dataloader_count,
        dataloader_max_ms=dataloader_max / 1000.0,
        dataloader_top_names=_top_names(data.dataloader),
        runtime_launch_count=data.runtime_launch_count,
        timeline=[TimelineEvent.model_validate(item) for item in data.timeline],
        timeline_total_events=data.timeline_total_events,
        warnings=warnings,
    )
    advisor = build_advisor_report(metrics, advisor_config)
    return metrics, advisor


def kernels_to_dataframe(metrics: TraceMetrics):
    """Return the kernel table as a pandas DataFrame (analysis/CI notebooks)."""

    import pandas as pd

    return pd.DataFrame(
        [
            {
                "key": kernel.key,
                "name": kernel.name,
                "count": kernel.count,
                "total_ms": kernel.total_ms,
                "mean_ms": kernel.mean_ms,
                "min_ms": kernel.min_ms,
                "max_ms": kernel.max_ms,
                "pct_gpu_time": kernel.pct_gpu_time,
            }
            for kernel in metrics.kernels
        ]
    )


def analyze_trace(
    path: str | Path,
    *,
    max_file_bytes: int | None = None,
    max_timeline_events: int = 4000,
    prefer_ijson: bool = True,
    compute_hash: bool = True,
    advisor_config=None,
) -> tuple[TraceMetrics, AdvisorReport]:
    """Parse and analyze a trace file in one call."""

    data = parse_trace(
        path,
        max_file_bytes=max_file_bytes,
        max_timeline_events=max_timeline_events,
        prefer_ijson=prefer_ijson,
        compute_hash=compute_hash,
    )
    return analyze_raw(
        data,
        max_timeline_events=max_timeline_events,
        advisor_config=advisor_config,
    )