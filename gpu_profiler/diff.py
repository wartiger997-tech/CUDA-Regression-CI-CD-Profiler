"""Baseline vs candidate diffing and top-kernel regression ranking."""

from __future__ import annotations

import difflib
from datetime import datetime, timezone
from typing import Any

from .advisor import SEVERITY_ORDER
from .gate import GateConfig, build_gate
from .models import (
    AdvisorFinding,
    AdvisorReport,
    DeltaStatus,
    DiffResult,
    KernelDelta,
    MetricDelta,
    SeverityReport,
    TraceMetrics,
)
from .severity import compute_severity
from .taxonomy import kernel_family
from .trace_parser import normalize_kernel_name

EPSILON = 1e-9


def _pct_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None:
        return None
    if abs(baseline) < EPSILON:
        return None
    return (candidate - baseline) / abs(baseline) * 100.0


def _status(delta: float | None, *, higher_is_worse: bool) -> DeltaStatus:
    if delta is None or abs(delta) <= EPSILON:
        return "unknown" if delta is None else "unchanged"
    if higher_is_worse:
        return "regression" if delta > 0 else "improvement"
    return "improvement" if delta > 0 else "regression"


def _metric(
    *,
    key: str,
    label: str,
    baseline: float | None,
    candidate: float | None,
    unit: str,
    higher_is_worse: bool,
    decimals: int = 2,
) -> MetricDelta:
    delta = (
        candidate - baseline
        if baseline is not None and candidate is not None
        else None
    )
    return MetricDelta(
        key=key,
        label=label,
        baseline=baseline,
        candidate=candidate,
        delta=delta,
        pct_change=_pct_change(baseline, candidate),
        unit=unit,
        higher_is_worse=higher_is_worse,
        status=_status(delta, higher_is_worse=higher_is_worse),
        decimals=decimals,
    )


def build_metric_deltas(
    baseline: TraceMetrics, candidate: TraceMetrics
) -> list[MetricDelta]:
    """Exact deltas for the KPI cards and gate."""

    return [
        _metric(
            key="step_time_ms",
            label="Step Time (mean)",
            baseline=baseline.step_stats.mean_ms,
            candidate=candidate.step_stats.mean_ms,
            unit="ms",
            higher_is_worse=True,
            decimals=3,
        ),
        _metric(
            key="step_p99_ms",
            label="Step Time (p99)",
            baseline=baseline.step_stats.p99_ms,
            candidate=candidate.step_stats.p99_ms,
            unit="ms",
            higher_is_worse=True,
            decimals=3,
        ),
        _metric(
            key="gpu_active_pct",
            label="GPU Active",
            baseline=baseline.gpu_active_pct,
            candidate=candidate.gpu_active_pct,
            unit="%",
            higher_is_worse=False,
            decimals=2,
        ),
        _metric(
            key="cpu_idle_bubble_pct",
            label="CPU Idle Bubble",
            baseline=baseline.cpu_idle_bubble_pct,
            candidate=candidate.cpu_idle_bubble_pct,
            unit="%",
            higher_is_worse=True,
            decimals=2,
        ),
        _metric(
            key="peak_vram_gb",
            label="Peak VRAM",
            baseline=baseline.peak_vram_gb,
            candidate=candidate.peak_vram_gb,
            unit="GB",
            higher_is_worse=True,
            decimals=3,
        ),
        _metric(
            key="peak_reserved_gb",
            label="Peak Reserved VRAM",
            baseline=baseline.peak_reserved_gb,
            candidate=candidate.peak_reserved_gb,
            unit="GB",
            higher_is_worse=True,
            decimals=3,
        ),
        _metric(
            key="total_kernel_ms",
            label="Total Kernel Time",
            baseline=baseline.total_kernel_ms,
            candidate=candidate.total_kernel_ms,
            unit="ms",
            higher_is_worse=True,
            decimals=3,
        ),
        _metric(
            key="throughput_steps_per_s",
            label="Throughput",
            baseline=baseline.throughput_steps_per_s,
            candidate=candidate.throughput_steps_per_s,
            unit="steps/s",
            higher_is_worse=False,
            decimals=2,
        ),
        _metric(
            key="gpu_efficiency_pct",
            label="GPU Efficiency",
            baseline=baseline.gpu_efficiency_pct,
            candidate=candidate.gpu_efficiency_pct,
            unit="%",
            higher_is_worse=False,
            decimals=2,
        ),
        _metric(
            key="sync_ms",
            label="CUDA Sync Time",
            baseline=baseline.sync_ms,
            candidate=candidate.sync_ms,
            unit="ms",
            higher_is_worse=True,
            decimals=3,
        ),
    ]


def _kernel_key(name: str, mode: str) -> str:
    if mode == "exact":
        return name
    return normalize_kernel_name(name)


def _fuzzy_candidate_map(
    base_names: list[str], cand_names: list[str], *, threshold: float = 0.92
) -> dict[str, str]:
    """Greedy deterministic fuzzy matching for unmatched kernel names.

    Only used when ``kernel_match="fuzzy"``.  The candidate map is capped to keep
    the diff engine bounded on pathological traces with thousands of templates.
    """

    if len(base_names) > 800 or len(cand_names) > 800:
        return {}
    pairs: list[tuple[float, str, str]] = []
    for cand in cand_names:
        for base in base_names:
            ratio = difflib.SequenceMatcher(None, base, cand).ratio()
            # A clone/suffix variant is a strong signal even when the raw
            # similarity is diluted by a long template tail.
            if min(len(base), len(cand)) >= 8 and (base in cand or cand in base):
                ratio = max(ratio, 0.95)
            if ratio >= threshold:
                pairs.append((ratio, base, cand))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_base: set[str] = set()
    mapping: dict[str, str] = {}
    for _ratio, base, cand in pairs:
        if base in used_base or cand in mapping:
            continue
        used_base.add(base)
        mapping[cand] = base
    return mapping


def build_kernel_deltas(
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    *,
    match: str = "normalized",
) -> list[KernelDelta]:
    """Union of kernel names with exact per-kernel deltas.

    ``match`` controls baseline/candidate pairing:
      * ``exact``      -- raw display name,
      * ``normalized`` -- strip ``void``/hex/launch-bounds noise (default),
      * ``fuzzy``      -- normalized + deterministic 0.92 similarity fallback.
    """

    base_by_key = {_kernel_key(kernel.name, match): kernel for kernel in baseline.kernels}
    cand_by_key = {_kernel_key(kernel.name, match): kernel for kernel in candidate.kernels}

    if match == "fuzzy":
        unmatched_base = [key for key in base_by_key if key not in cand_by_key]
        unmatched_cand = [key for key in cand_by_key if key not in base_by_key]
        mapping = _fuzzy_candidate_map(unmatched_base, unmatched_cand)
        for cand_key, base_key in mapping.items():
            cand_by_key[base_key] = cand_by_key.pop(cand_key)

    deltas: list[KernelDelta] = []
    for key in sorted(set(base_by_key) | set(cand_by_key)):
        base = base_by_key.get(key)
        cand = cand_by_key.get(key)
        base_ms = base.total_ms if base else 0.0
        cand_ms = cand.total_ms if cand else 0.0
        delta = cand_ms - base_ms
        if base is None and cand is not None:
            status: DeltaStatus = "new"
        elif cand is None and base is not None:
            status = "removed"
        else:
            status = _status(delta, higher_is_worse=True)
        display = (cand or base).name if (cand or base) else key
        deltas.append(
            KernelDelta(
                name=display,
                key=key,
                family=kernel_family(display),
                baseline_ms=base_ms,
                candidate_ms=cand_ms,
                delta_ms=delta,
                pct_change=_pct_change(base_ms, cand_ms),
                baseline_count=base.count if base else 0,
                candidate_count=cand.count if cand else 0,
                status=status,
            )
        )
    deltas.sort(key=lambda item: (-item.delta_ms, item.name))
    return deltas


def _finding_rank(finding: AdvisorFinding) -> tuple[int, str, str]:
    return (SEVERITY_ORDER.get(finding.severity, 9), finding.category, finding.id)


def diff_advisors(
    baseline: AdvisorReport, candidate: AdvisorReport
) -> tuple[list[AdvisorFinding], list[AdvisorFinding]]:
    base_by_id = {finding.id: finding for finding in baseline.findings}
    cand_by_id = {finding.id: finding for finding in candidate.findings}

    new_findings: list[AdvisorFinding] = []
    for finding in candidate.findings:
        previous = base_by_id.get(finding.id)
        if previous is None or SEVERITY_ORDER.get(finding.severity, 9) < SEVERITY_ORDER.get(previous.severity, 9):
            new_findings.append(finding)
    resolved = [finding for finding in baseline.findings if finding.id not in cand_by_id]
    new_findings.sort(key=_finding_rank)
    resolved.sort(key=_finding_rank)
    return new_findings, resolved


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _build_summary(
    metrics: list[MetricDelta],
    kernel_regression_count: int,
    gate_passed: bool,
) -> str:
    by_key = {item.key: item for item in metrics}
    parts: list[str] = []
    step = by_key.get("step_time_ms")
    if step and step.pct_change is not None:
        parts.append(f"step {step.pct_change:+.2f}%")
    gpu = by_key.get("gpu_active_pct")
    if gpu and gpu.delta is not None:
        parts.append(f"GPU active {gpu.delta:+.2f} pp")
    idle = by_key.get("cpu_idle_bubble_pct")
    if idle and idle.delta is not None:
        parts.append(f"CPU idle {idle.delta:+.2f} pp")
    vram = by_key.get("peak_vram_gb")
    if vram and vram.pct_change is not None:
        parts.append(f"VRAM {vram.pct_change:+.2f}%")
    parts.append(f"{kernel_regression_count} kernel regression(s)")
    parts.append(f"gate {'PASS' if gate_passed else 'FAIL'}")
    return " | ".join(parts)


def build_diff(
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    baseline_advisor: AdvisorReport,
    candidate_advisor: AdvisorReport,
    *,
    config: GateConfig | None = None,
    baseline_id: str | None = None,
    candidate_id: str | None = None,
    baseline_name: str | None = None,
    candidate_name: str | None = None,
) -> DiffResult:
    """Build the complete, deterministic diff result."""

    cfg = config or GateConfig()
    metrics = build_metric_deltas(baseline, candidate)
    all_kernels = build_kernel_deltas(baseline, candidate, match=cfg.kernel_match)
    regressions_all = [
        item for item in all_kernels if item.status in {"regression", "new"}
    ]
    improvements_all = [item for item in all_kernels if item.status == "improvement"]
    new_kernels = [item for item in all_kernels if item.status == "new"]
    removed_kernels = [item for item in all_kernels if item.status == "removed"]

    gate = build_gate(baseline, candidate, regressions_all, cfg)
    severity = SeverityReport.model_validate(
        compute_severity(baseline, candidate, regressions_all)
    )
    new_findings, resolved_findings = diff_advisors(baseline_advisor, candidate_advisor)

    return DiffResult(
        baseline_id=baseline_id,
        candidate_id=candidate_id,
        baseline_name=baseline_name or baseline.trace_name,
        candidate_name=candidate_name or candidate.trace_name,
        trace_sha256=candidate.trace_sha256,
        metrics=metrics,
        kernel_regressions=regressions_all[: cfg.top_k],
        kernel_improvements=improvements_all[: cfg.top_k],
        new_kernels=new_kernels[: cfg.top_k],
        removed_kernels=removed_kernels[: cfg.top_k],
        kernel_regression_count=len(regressions_all),
        advisor=candidate_advisor,
        new_findings=new_findings,
        resolved_findings=resolved_findings,
        gate=gate,
        severity=severity,
        summary=_build_summary(metrics, len(regressions_all), gate.passed),
        generated_at=datetime.now(timezone.utc),
    )


def diff_from_paths(
    baseline_path: str,
    candidate_path: str,
    *,
    config: GateConfig | None = None,
    max_file_bytes: int | None = None,
    max_timeline_events: int = 4000,
    advisor_config=None,
) -> DiffResult:
    """Parse two traces and diff them (used by the CLI)."""

    from .analyzer import analyze_trace

    base_metrics, base_advisor = analyze_trace(
        baseline_path,
        max_file_bytes=max_file_bytes,
        max_timeline_events=max_timeline_events,
        advisor_config=advisor_config,
    )
    cand_metrics, cand_advisor = analyze_trace(
        candidate_path,
        max_file_bytes=max_file_bytes,
        max_timeline_events=max_timeline_events,
        advisor_config=advisor_config,
    )
    return build_diff(
        base_metrics,
        cand_metrics,
        base_advisor,
        cand_advisor,
        config=config,
        baseline_name=str(baseline_path),
        candidate_name=str(candidate_path),
    )


def diff_from_runs(
    baseline_paths: list[str],
    candidate_paths: list[str],
    *,
    config: GateConfig | None = None,
    max_file_bytes: int | None = None,
    max_timeline_events: int = 4000,
    advisor_config=None,
) -> DiffResult:
    """Diff single runs or median-aggregate repeated runs."""

    from .aggregate import aggregate_from_paths, build_aggregate_report
    from .analyzer import analyze_trace

    if len(baseline_paths) > 1 or len(candidate_paths) > 1:
        base_metrics = aggregate_from_paths(
            baseline_paths,
            max_file_bytes=max_file_bytes,
            max_timeline_events=max_timeline_events,
            advisor_config=advisor_config,
        )
        cand_metrics = aggregate_from_paths(
            candidate_paths,
            max_file_bytes=max_file_bytes,
            max_timeline_events=max_timeline_events,
            advisor_config=advisor_config,
        )
        base_advisor = build_aggregate_report(base_metrics, advisor_config)
        cand_advisor = build_aggregate_report(cand_metrics, advisor_config)
    else:
        base_metrics, base_advisor = analyze_trace(
            baseline_paths[0],
            max_file_bytes=max_file_bytes,
            max_timeline_events=max_timeline_events,
            advisor_config=advisor_config,
        )
        cand_metrics, cand_advisor = analyze_trace(
            candidate_paths[0],
            max_file_bytes=max_file_bytes,
            max_timeline_events=max_timeline_events,
            advisor_config=advisor_config,
        )
    return build_diff(
        base_metrics,
        cand_metrics,
        base_advisor,
        cand_advisor,
        config=config,
        baseline_name=", ".join(baseline_paths),
        candidate_name=", ".join(candidate_paths),
    )


def diff_to_dict(diff: DiffResult) -> dict[str, Any]:
    """JSON-safe dict (Pydantic's ``model_dump`` with UTC datetimes)."""

    return diff.model_dump(mode="json")