"""Deterministic ``BottleneckAdvisor``.

Every rule has a fixed id, fixed thresholds and a stable sort order so the same
trace always produces byte-identical findings.  This is important for CI: a
finding that appears/disappears between runs should be caused by the trace, not
by dictionary iteration order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .models import AdvisorFinding, AdvisorReport, TraceMetrics

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class AdvisorConfig:
    dataloader_pct: float = 5.0
    dataloader_min_ms: float = 10.0
    dataloader_critical_pct: float = 15.0
    sync_pct: float = 3.0
    sync_min_ms: float = 5.0
    sync_critical_pct: float = 10.0
    fragmentation_pct: float = 20.0
    fragmentation_critical_pct: float = 35.0
    fragmentation_spike_pp: float = 10.0
    fragmentation_spike_critical_pp: float = 20.0
    gpu_idle_pct: float = 15.0
    gpu_idle_critical_pct: float = 30.0
    hotspot_pct: float = 30.0
    hotspot_critical_pct: float = 50.0
    jitter_ratio: float = 2.0
    low_gpu_active_pct: float = 30.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> AdvisorConfig:
        values = values or {}
        return cls(
            dataloader_pct=float(values.get("dataloader_pct", 5.0)),
            dataloader_min_ms=float(values.get("dataloader_min_ms", 10.0)),
            dataloader_critical_pct=float(values.get("dataloader_critical_pct", 15.0)),
            sync_pct=float(values.get("sync_pct", 3.0)),
            sync_min_ms=float(values.get("sync_min_ms", 5.0)),
            sync_critical_pct=float(values.get("sync_critical_pct", 10.0)),
            fragmentation_pct=float(values.get("fragmentation_pct", 20.0)),
            fragmentation_critical_pct=float(
                values.get("fragmentation_critical_pct", 35.0)
            ),
            fragmentation_spike_pp=float(values.get("fragmentation_spike_pp", 10.0)),
            fragmentation_spike_critical_pp=float(
                values.get("fragmentation_spike_critical_pp", 20.0)
            ),
            gpu_idle_pct=float(values.get("gpu_idle_pct", 15.0)),
            gpu_idle_critical_pct=float(values.get("gpu_idle_critical_pct", 30.0)),
            hotspot_pct=float(values.get("hotspot_pct", 30.0)),
            hotspot_critical_pct=float(values.get("hotspot_critical_pct", 50.0)),
            jitter_ratio=float(values.get("jitter_ratio", 2.0)),
            low_gpu_active_pct=float(values.get("low_gpu_active_pct", 30.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator * 100.0


def _finding(
    *,
    finding_id: str,
    severity: str,
    category: str,
    title: str,
    detail: str,
    recommendation: str,
    observed: float | None = None,
    threshold: float | None = None,
    evidence: dict[str, Any] | None = None,
) -> AdvisorFinding:
    return AdvisorFinding(
        id=finding_id,
        severity=severity,  # type: ignore[arg-type]
        category=category,
        title=title,
        detail=detail,
        recommendation=recommendation,
        observed=observed,
        threshold=threshold,
        evidence=evidence or {},
    )


def build_advisor_report(
    metrics: TraceMetrics, config: AdvisorConfig | None = None
) -> AdvisorReport:
    """Run all deterministic bottleneck rules against *metrics*."""

    cfg = config or AdvisorConfig()
    findings: list[AdvisorFinding] = []
    step_total = max(metrics.step_stats.total_ms, 0.0)
    median_step = max(metrics.step_stats.median_ms, 0.0)

    # 1. DataLoader stalls -------------------------------------------------
    if metrics.dataloader_count > 0 and metrics.dataloader_ms > 0:
        dataloader_pct = _pct(metrics.dataloader_ms, step_total)
        max_step = max(median_step, cfg.dataloader_min_ms)
        is_stall = dataloader_pct > cfg.dataloader_pct or metrics.dataloader_max_ms > max_step
        if is_stall:
            critical = (
                dataloader_pct > cfg.dataloader_critical_pct
                or metrics.dataloader_max_ms > max_step * 2
            )
            findings.append(
                _finding(
                    finding_id="dataloader_stall",
                    severity="critical" if critical else "warning",
                    category="input_pipeline",
                    title="DataLoader stall detected",
                    detail=(
                        f"DataLoader-related events consumed {metrics.dataloader_ms:.2f} ms "
                        f"({dataloader_pct:.1f}% of step time); longest event "
                        f"{metrics.dataloader_max_ms:.2f} ms."
                    ),
                    recommendation=(
                        "Increase num_workers, enable persistent_workers/prefetch_factor, "
                        "pin memory, or move CPU preprocessing to the GPU."
                    ),
                    observed=round(dataloader_pct, 3),
                    threshold=cfg.dataloader_pct,
                    evidence={
                        "dataloader_ms": metrics.dataloader_ms,
                        "dataloader_count": metrics.dataloader_count,
                        "dataloader_max_ms": metrics.dataloader_max_ms,
                        "top_names": metrics.dataloader_top_names,
                    },
                )
            )

    # 2. Host-to-device synchronisation overhead ---------------------------
    if metrics.sync_count > 0 or metrics.h2d_count > 0:
        overhead_ms = metrics.sync_ms + metrics.h2d_ms
        overhead_pct = _pct(overhead_ms, step_total)
        if overhead_pct > cfg.sync_pct and overhead_ms > cfg.sync_min_ms:
            critical = overhead_pct > cfg.sync_critical_pct
            findings.append(
                _finding(
                    finding_id="h2d_sync_overhead",
                    severity="critical" if critical else "warning",
                    category="host_device",
                    title="Host-to-device / synchronisation overhead",
                    detail=(
                        f"Synchronisation and HtoD copies consumed {overhead_ms:.2f} ms "
                        f"({overhead_pct:.1f}% of step time) across "
                        f"{metrics.sync_count} sync call(s) and {metrics.h2d_count} HtoD copy(ies)."
                    ),
                    recommendation=(
                        "Use pinned memory + non_blocking=True, overlap copies with compute, "
                        "avoid torch.cuda.synchronize() in the hot loop, and keep tensors on GPU."
                    ),
                    observed=round(overhead_pct, 3),
                    threshold=cfg.sync_pct,
                    evidence={
                        "sync_ms": metrics.sync_ms,
                        "sync_count": metrics.sync_count,
                        "h2d_ms": metrics.h2d_ms,
                        "h2d_count": metrics.h2d_count,
                        "sync_top_names": metrics.sync_top_names,
                    },
                )
            )

    # 3. VRAM fragmentation ------------------------------------------------
    if metrics.fragmentation_pct is not None or metrics.fragmentation_spike_pp is not None:
        frag = metrics.fragmentation_pct or 0.0
        spike = metrics.fragmentation_spike_pp or 0.0
        if frag > cfg.fragmentation_pct or spike > cfg.fragmentation_spike_pp:
            critical = (
                frag > cfg.fragmentation_critical_pct
                or spike > cfg.fragmentation_spike_critical_pp
            )
            findings.append(
                _finding(
                    finding_id="vram_fragmentation",
                    severity="critical" if critical else "warning",
                    category="memory",
                    title="VRAM fragmentation spike",
                    detail=(
                        f"Peak reserved-but-unallocated memory was {frag:.1f}% "
                        f"(largest increase {spike:.1f} pp between snapshots)."
                    ),
                    recommendation=(
                        "Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, avoid many "
                        "variable-size allocations, and reuse buffers / use torch.utils.checkpoint."
                    ),
                    observed=round(frag, 3),
                    threshold=cfg.fragmentation_pct,
                    evidence={
                        "fragmentation_pct": metrics.fragmentation_pct,
                        "fragmentation_spike_pp": metrics.fragmentation_spike_pp,
                        "peak_vram_gb": metrics.peak_vram_gb,
                        "peak_reserved_gb": metrics.peak_reserved_gb,
                    },
                )
            )

    # 4. CPU idle bubble ---------------------------------------------------
    if metrics.cpu_idle_bubble_pct > cfg.gpu_idle_pct:
        critical = metrics.cpu_idle_bubble_pct > cfg.gpu_idle_critical_pct
        findings.append(
            _finding(
                finding_id="gpu_idle_bubble",
                severity="critical" if critical else "warning",
                category="utilisation",
                title="GPU idle bubble (CPU-bound step)",
                detail=(
                    f"CPU idle bubble is {metrics.cpu_idle_bubble_pct:.1f}% of step time; "
                    f"GPU is active {metrics.gpu_active_pct:.1f}% of the trace."
                ),
                recommendation=(
                    "Increase batch size, use CUDA graphs / torch.compile, overlap DataLoader "
                    "with compute, and reduce host-side Python work in the training loop."
                ),
                observed=round(metrics.cpu_idle_bubble_pct, 3),
                threshold=cfg.gpu_idle_pct,
                evidence={
                    "cpu_idle_bubble_pct": metrics.cpu_idle_bubble_pct,
                    "gpu_active_pct": metrics.gpu_active_pct,
                    "step_total_ms": metrics.step_stats.total_ms,
                },
            )
        )

    # 5. Single-kernel hotspot --------------------------------------------
    if metrics.kernels:
        top = metrics.kernels[0]
        if top.pct_gpu_time > cfg.hotspot_pct:
            critical = top.pct_gpu_time > cfg.hotspot_critical_pct
            findings.append(
                _finding(
                    finding_id="kernel_hotspot",
                    severity="critical" if critical else "warning",
                    category="kernel",
                    title="Dominant CUDA kernel hotspot",
                    detail=(
                        f"'{top.name}' accounts for {top.pct_gpu_time:.1f}% of GPU busy time "
                        f"({top.total_ms:.2f} ms over {top.count} launches)."
                    ),
                    recommendation=(
                        "Profile this kernel with Nsight Compute, consider a fused/optimised "
                        "implementation, tune block/grid size, or use torch.compile."
                    ),
                    observed=round(top.pct_gpu_time, 3),
                    threshold=cfg.hotspot_pct,
                    evidence={
                        "kernel": top.name,
                        "total_ms": top.total_ms,
                        "count": top.count,
                        "mean_ms": top.mean_ms,
                    },
                )
            )

    # 6. Step-time jitter --------------------------------------------------
    if (
        metrics.step_stats.count >= 3
        and median_step > 0
        and metrics.step_stats.p99_ms / median_step > cfg.jitter_ratio
    ):
        ratio = metrics.step_stats.p99_ms / median_step
        findings.append(
            _finding(
                finding_id="step_time_jitter",
                severity="warning",
                category="latency",
                title="High step-time jitter",
                detail=(
                    f"p99 step time is {ratio:.2f}x the median "
                    f"({metrics.step_stats.p99_ms:.2f} ms vs {median_step:.2f} ms)."
                ),
                recommendation=(
                    "Look for periodic CPU work, checkpointing, logging, allocator churn or "
                    "other host-device synchronisation in the slow steps."
                ),
                observed=round(ratio, 3),
                threshold=cfg.jitter_ratio,
                evidence={
                    "median_ms": metrics.step_stats.median_ms,
                    "p90_ms": metrics.step_stats.p90_ms,
                    "p99_ms": metrics.step_stats.p99_ms,
                    "max_ms": metrics.step_stats.max_ms,
                },
            )
        )

    # 7. Low GPU utilisation (informational) -------------------------------
    if (
        metrics.gpu_active_pct < cfg.low_gpu_active_pct
        and metrics.gpu_busy_ms > 0
        and metrics.cpu_idle_bubble_pct <= cfg.gpu_idle_pct
    ):
        findings.append(
            _finding(
                finding_id="low_gpu_utilisation",
                severity="info",
                category="utilisation",
                title="Low GPU utilisation",
                detail=(
                    f"GPU was active for only {metrics.gpu_active_pct:.1f}% of the trace "
                    f"({metrics.gpu_busy_ms:.2f} ms busy)."
                ),
                recommendation=(
                    "Check for small kernels, frequent host-device transfers, or a CPU-bound "
                    "pipeline; capture a larger trace for stable percentages."
                ),
                observed=round(metrics.gpu_active_pct, 3),
                threshold=cfg.low_gpu_active_pct,
                evidence={"gpu_busy_ms": metrics.gpu_busy_ms},
            )
        )

    # 8. Parse / data-quality warnings ------------------------------------
    if metrics.parse_error_count > 0:
        findings.append(
            _finding(
                finding_id="trace_parse_errors",
                severity="warning",
                category="data_quality",
                title="Malformed trace events skipped",
                detail=f"{metrics.parse_error_count} event(s) could not be parsed.",
                recommendation="Regenerate the trace with a supported torch.profiler version.",
                observed=float(metrics.parse_error_count),
                evidence={"errors": metrics.parse_errors[:10]},
            )
        )
    if metrics.step_stats.source == "trace_span":
        findings.append(
            _finding(
                finding_id="missing_profiler_steps",
                severity="info",
                category="data_quality",
                title="No ProfilerStep annotations",
                detail="Step metrics fall back to the full trace span.",
                recommendation="Wrap the training loop with torch.profiler's schedule/ProfilerStep.",
                evidence={"trace_span_ms": metrics.trace_span_ms},
            )
        )

    findings.sort(
        key=lambda f: (
            SEVERITY_ORDER.get(f.severity, 9),
            f.category,
            f.id,
            f.title,
        )
    )
    return AdvisorReport(
        findings=findings,
        critical_count=sum(1 for f in findings if f.severity == "critical"),
        warning_count=sum(1 for f in findings if f.severity == "warning"),
        info_count=sum(1 for f in findings if f.severity == "info"),
        config=cfg.to_dict(),
    )