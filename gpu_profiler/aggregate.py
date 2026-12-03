"""Multi-run aggregation for noise-resistant CI metrics.

Aggregating repeated runs with the **median** is much more stable than a single
noisy trace.  Numeric metrics are median-aggregated, kernels are matched by their
normalised key and median-aggregated, and the representative timeline is taken
from the run whose mean step time is closest to the aggregate median.
"""

from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path

from .advisor import build_advisor_report
from .analyzer import analyze_trace
from .models import KernelStat, StepStats, TraceMetrics
from .taxonomy import kernel_family

_NUMERIC_FIELDS = (
    "trace_span_ms",
    "gpu_active_pct",
    "gpu_busy_ms",
    "cpu_idle_bubble_pct",
    "cpu_busy_ms",
    "peak_vram_gb",
    "peak_reserved_gb",
    "fragmentation_pct",
    "fragmentation_spike_pp",
    "total_kernel_ms",
    "throughput_steps_per_s",
    "gpu_efficiency_pct",
    "memcpy_total_ms",
    "h2d_ms",
    "dtoh_ms",
    "dtod_ms",
    "sync_ms",
    "dataloader_ms",
    "dataloader_max_ms",
    "memcpy_bytes",
    "memcpy_bandwidth_gbps",
)

_STEP_FIELDS = (
    "total_ms",
    "mean_ms",
    "median_ms",
    "p90_ms",
    "p99_ms",
    "min_ms",
    "max_ms",
)


def _median(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(statistics.median(present))


def _aggregate_kernels(runs: list[TraceMetrics], gpu_busy_ms: float) -> list[KernelStat]:
    grouped: dict[str, list[KernelStat]] = {}
    for run in runs:
        for kernel in run.kernels:
            grouped.setdefault(kernel.key or kernel.name, []).append(kernel)

    kernels: list[KernelStat] = []
    for key, items in grouped.items():
        total = _median([item.total_ms for item in items]) or 0.0
        count = int(statistics.median([item.count for item in items]))
        mean = total / count if count else 0.0
        kernels.append(
            KernelStat(
                name=items[0].name,
                key=key,
                family=kernel_family(items[0].name),
                count=max(count, 1),
                total_ms=total,
                mean_ms=mean,
                min_ms=_median([item.min_ms for item in items]) or 0.0,
                max_ms=_median([item.max_ms for item in items]) or 0.0,
                pct_gpu_time=(total / gpu_busy_ms * 100.0) if gpu_busy_ms > 0 else 0.0,
            )
        )
    kernels.sort(key=lambda item: (-item.total_ms, item.name))
    return kernels


def aggregate_metrics(runs: list[TraceMetrics]) -> TraceMetrics:
    """Aggregate 2+ runs into one representative :class:`TraceMetrics`."""

    if not runs:
        raise ValueError("at least one run is required")
    if len(runs) == 1:
        return runs[0]

    values: dict[str, float | None] = {
        field: _median([getattr(run, field) for run in runs]) for field in _NUMERIC_FIELDS
    }
    step_values = {
        field: _median([getattr(run.step_stats, field) for run in runs]) or 0.0
        for field in _STEP_FIELDS
    }
    source = Counter(run.step_stats.source for run in runs).most_common(1)[0][0]
    gpu_busy = values.get("gpu_busy_ms") or 0.0
    kernels = _aggregate_kernels(runs, gpu_busy)

    mean_step = step_values["mean_ms"]
    representative = min(
        runs, key=lambda run: abs(run.step_stats.mean_ms - mean_step)
    )
    warnings = sorted({warning for run in runs for warning in run.warnings})
    parse_errors = [error for run in runs for error in run.parse_errors]

    metrics = TraceMetrics(
        trace_name=f"aggregate ({len(runs)} runs)",
        schema_version=runs[0].schema_version,
        distributed_info=runs[0].distributed_info,
        device_properties=runs[0].device_properties,
        event_count=sum(run.event_count for run in runs),
        parse_error_count=sum(run.parse_error_count for run in runs),
        parse_errors=parse_errors[:20],
        trace_sha256=None,
        file_size_bytes=sum(run.file_size_bytes or 0 for run in runs),
        trace_start_ts=min(run.trace_start_ts for run in runs),
        trace_span_ms=values.get("trace_span_ms") or 0.0,
        step_stats=StepStats(
            count=int(statistics.median([run.step_stats.count for run in runs])),
            total_ms=step_values["total_ms"],
            mean_ms=step_values["mean_ms"],
            median_ms=step_values["median_ms"],
            p90_ms=step_values["p90_ms"],
            p99_ms=step_values["p99_ms"],
            min_ms=step_values["min_ms"],
            max_ms=step_values["max_ms"],
            source=source,  # type: ignore[arg-type]
        ),
        gpu_active_pct=values.get("gpu_active_pct") or 0.0,
        gpu_busy_ms=gpu_busy,
        cpu_idle_bubble_pct=values.get("cpu_idle_bubble_pct") or 0.0,
        cpu_busy_ms=values.get("cpu_busy_ms") or 0.0,
        peak_vram_gb=values.get("peak_vram_gb"),
        peak_reserved_gb=values.get("peak_reserved_gb"),
        fragmentation_pct=values.get("fragmentation_pct"),
        fragmentation_spike_pp=values.get("fragmentation_spike_pp"),
        total_kernel_ms=values.get("total_kernel_ms") or 0.0,
        kernel_count=len(kernels),
        kernels=kernels,
        throughput_steps_per_s=values.get("throughput_steps_per_s") or 0.0,
        gpu_efficiency_pct=values.get("gpu_efficiency_pct") or 0.0,
        memcpy_total_ms=values.get("memcpy_total_ms") or 0.0,
        h2d_ms=values.get("h2d_ms") or 0.0,
        dtoh_ms=values.get("dtoh_ms") or 0.0,
        dtod_ms=values.get("dtod_ms") or 0.0,
        memcpy_count=int(statistics.median([run.memcpy_count for run in runs])),
        h2d_count=int(statistics.median([run.h2d_count for run in runs])),
        dtoh_count=int(statistics.median([run.dtoh_count for run in runs])),
        dtod_count=int(statistics.median([run.dtod_count for run in runs])),
        memcpy_bytes=values.get("memcpy_bytes") or 0.0,
        memcpy_bandwidth_gbps=values.get("memcpy_bandwidth_gbps") or 0.0,
        sync_ms=values.get("sync_ms") or 0.0,
        sync_count=int(statistics.median([run.sync_count for run in runs])),
        sync_top_names=representative.sync_top_names,
        dataloader_ms=values.get("dataloader_ms") or 0.0,
        dataloader_count=int(statistics.median([run.dataloader_count for run in runs])),
        dataloader_max_ms=values.get("dataloader_max_ms") or 0.0,
        dataloader_top_names=representative.dataloader_top_names,
        runtime_launch_count=int(
            statistics.median([run.runtime_launch_count for run in runs])
        ),
        timeline=representative.timeline,
        timeline_total_events=representative.timeline_total_events,
        warnings=warnings,
    )
    return metrics


def aggregate_from_paths(
    paths: list[str | Path],
    *,
    max_file_bytes: int | None = None,
    max_timeline_events: int = 4000,
    advisor_config=None,
) -> TraceMetrics:
    runs = [
        analyze_trace(
            path,
            max_file_bytes=max_file_bytes,
            max_timeline_events=max_timeline_events,
            compute_hash=False,
            advisor_config=advisor_config,
        )[0]
        for path in paths
    ]
    metrics = aggregate_metrics(runs)
    metrics = metrics.model_copy(
        update={"warnings": metrics.warnings + ["Aggregated from multiple runs; advisor is rebuilt."]}
    )
    return metrics


def build_aggregate_report(metrics: TraceMetrics, config=None):
    return build_advisor_report(metrics, config)