"""CI regression gate.

The gate is intentionally conservative and deterministic:

* only metrics listed in ``fail_on`` can fail the build;
* a missing baseline/candidate metric is reported as ``unknown`` and does not
  silently pass as a zero;
* kernel regressions require both a minimum absolute delta (to avoid noise from
  micro-kernels) and either a relative or absolute threshold breach.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .models import (
    GateCheck,
    GateResult,
    KernelDelta,
    TraceMetrics,
)
from .severity import compute_severity

VALID_FAIL_ON = frozenset(
    {"latency", "vram", "kernel", "gpu_active", "cpu_idle", "severity"}
)


@dataclass(frozen=True)
class GateConfig:
    max_latency_increase_pct: float = 5.0
    max_step_time_ms: float | None = None
    max_p95_latency_increase_pct: float | None = None
    max_p99_latency_increase_pct: float | None = None
    max_vram_increase_pct: float = 5.0
    max_kernel_regression_pct: float = 10.0
    max_kernel_regression_ms: float = 5.0
    max_kernel_regressions: int | None = None
    max_severity_score: float | None = None
    kernel_min_regression_ms: float = 1.0
    max_gpu_active_decrease_pp: float | None = None
    max_cpu_idle_increase_pp: float | None = None
    fail_on: frozenset[str] = field(default_factory=lambda: frozenset({"latency", "vram", "kernel"}))
    top_k: int = 10
    kernel_match: str = "normalized"

    def __post_init__(self) -> None:
        invalid = set(self.fail_on) - VALID_FAIL_ON
        if invalid:
            raise ValueError(f"invalid fail_on value(s): {sorted(invalid)}")
        if self.max_latency_increase_pct < 0:
            raise ValueError("max_latency_increase_pct must be >= 0")
        if self.max_step_time_ms is not None and self.max_step_time_ms < 0:
            raise ValueError("max_step_time_ms must be >= 0")
        if self.max_p95_latency_increase_pct is not None and self.max_p95_latency_increase_pct < 0:
            raise ValueError("max_p95_latency_increase_pct must be >= 0")
        if self.max_p99_latency_increase_pct is not None and self.max_p99_latency_increase_pct < 0:
            raise ValueError("max_p99_latency_increase_pct must be >= 0")
        if self.max_kernel_regressions is not None and self.max_kernel_regressions < 0:
            raise ValueError("max_kernel_regressions must be >= 0")
        if self.max_severity_score is not None and not 0 <= self.max_severity_score <= 100:
            raise ValueError("max_severity_score must be between 0 and 100")
        if self.max_vram_increase_pct < 0:
            raise ValueError("max_vram_increase_pct must be >= 0")
        if self.max_kernel_regression_pct < 0:
            raise ValueError("max_kernel_regression_pct must be >= 0")
        if self.kernel_min_regression_ms < 0:
            raise ValueError("kernel_min_regression_ms must be >= 0")
        if self.kernel_match not in {"exact", "normalized", "fuzzy"}:
            raise ValueError("kernel_match must be exact, normalized or fuzzy")

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> GateConfig:
        values = values or {}
        fail_on = values.get("fail_on", values.get("fail-on"))
        if isinstance(fail_on, str):
            fail_on = {part.strip() for part in fail_on.split(",") if part.strip()}
        elif fail_on is None:
            fail_on = {"latency", "vram", "kernel"}
        else:
            fail_on = {str(item) for item in fail_on}
        return cls(
            max_latency_increase_pct=float(values.get("max_latency_increase_pct", 5.0)),
            max_step_time_ms=(
                float(values["max_step_time_ms"])
                if values.get("max_step_time_ms") is not None
                else None
            ),
            max_p95_latency_increase_pct=(
                float(values["max_p95_latency_increase_pct"])
                if values.get("max_p95_latency_increase_pct") is not None
                else None
            ),
            max_p99_latency_increase_pct=(
                float(values["max_p99_latency_increase_pct"])
                if values.get("max_p99_latency_increase_pct") is not None
                else None
            ),
            max_vram_increase_pct=float(values.get("max_vram_increase_pct", 5.0)),
            max_kernel_regression_pct=float(values.get("max_kernel_regression_pct", 10.0)),
            max_kernel_regression_ms=float(values.get("max_kernel_regression_ms", 5.0)),
            max_kernel_regressions=(
                int(values["max_kernel_regressions"])
                if values.get("max_kernel_regressions") is not None
                else None
            ),
            max_severity_score=(
                float(values["max_severity_score"])
                if values.get("max_severity_score") is not None
                else None
            ),
            kernel_min_regression_ms=float(values.get("kernel_min_regression_ms", 1.0)),
            max_gpu_active_decrease_pp=(
                float(values["max_gpu_active_decrease_pp"])
                if values.get("max_gpu_active_decrease_pp") is not None
                else None
            ),
            max_cpu_idle_increase_pp=(
                float(values["max_cpu_idle_increase_pp"])
                if values.get("max_cpu_idle_increase_pp") is not None
                else None
            ),
            fail_on=frozenset(fail_on),
            top_k=int(values.get("top_k", 10)),
            kernel_match=str(values.get("kernel_match", "normalized")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_latency_increase_pct": self.max_latency_increase_pct,
            "max_step_time_ms": self.max_step_time_ms,
            "max_p95_latency_increase_pct": self.max_p95_latency_increase_pct,
            "max_p99_latency_increase_pct": self.max_p99_latency_increase_pct,
            "max_vram_increase_pct": self.max_vram_increase_pct,
            "max_kernel_regression_pct": self.max_kernel_regression_pct,
            "max_kernel_regression_ms": self.max_kernel_regression_ms,
            "max_kernel_regressions": self.max_kernel_regressions,
            "max_severity_score": self.max_severity_score,
            "kernel_min_regression_ms": self.kernel_min_regression_ms,
            "max_gpu_active_decrease_pp": self.max_gpu_active_decrease_pp,
            "max_cpu_idle_increase_pp": self.max_cpu_idle_increase_pp,
            "fail_on": sorted(self.fail_on),
            "top_k": self.top_k,
            "kernel_match": self.kernel_match,
        }


def _pct_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None:
        return None
    if baseline == 0:
        return None
    return (candidate - baseline) / abs(baseline) * 100.0


def _fmt(value: float | None, unit: str = "", decimals: int = 2) -> str:
    if value is None:
        return "n/a"
    suffix = f" {unit}" if unit else ""
    return f"{value:.{decimals}f}{suffix}"


def _latency_check(
    baseline: TraceMetrics, candidate: TraceMetrics, config: GateConfig
) -> GateCheck:
    base = baseline.step_stats.mean_ms
    cand = candidate.step_stats.mean_ms
    pct = _pct_change(base, cand)
    if pct is None:
        return GateCheck(
            name="latency",
            status="unknown",
            baseline=base,
            candidate=cand,
            threshold=config.max_latency_increase_pct,
            unit="%",
            detail="Baseline latency is zero or unavailable; cannot compute a relative delta.",
        )
    passed = pct <= config.max_latency_increase_pct
    return GateCheck(
        name="latency",
        status="passed" if passed else "failed",
        baseline=base,
        candidate=cand,
        delta=cand - base,
        pct_change=pct,
        threshold=config.max_latency_increase_pct,
        unit="%",
        detail=(
            f"Mean step time {_fmt(base, 'ms')} -> {_fmt(cand, 'ms')} "
            f"({pct:+.2f}%, limit +{config.max_latency_increase_pct:.2f}%)"
        ),
    )


def _absolute_latency_check(
    baseline: TraceMetrics, candidate: TraceMetrics, config: GateConfig
) -> GateCheck:
    if config.max_step_time_ms is None:
        return GateCheck(
            name="latency_absolute", status="skipped", detail="No absolute limit configured."
        )
    value = candidate.step_stats.mean_ms
    passed = value <= config.max_step_time_ms
    return GateCheck(
        name="latency_absolute",
        status="passed" if passed else "failed",
        baseline=baseline.step_stats.mean_ms,
        candidate=value,
        delta=value - baseline.step_stats.mean_ms,
        threshold=config.max_step_time_ms,
        unit="ms",
        detail=(
            f"Mean step time {_fmt(value, 'ms')} (limit "
            f"{_fmt(config.max_step_time_ms, 'ms')})"
        ),
    )


def _severity_check(
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    kernel_deltas: Iterable[KernelDelta],
    config: GateConfig,
) -> GateCheck:
    if config.max_severity_score is None:
        return GateCheck(
            name="severity", status="skipped", detail="No severity limit configured."
        )
    severity = compute_severity(baseline, candidate, list(kernel_deltas))
    score = float(severity["score"])
    passed = score <= config.max_severity_score
    return GateCheck(
        name="severity",
        status="passed" if passed else "failed",
        baseline=None,
        candidate=score,
        delta=score,
        threshold=config.max_severity_score,
        unit="/100",
        detail=(
            f"Regression severity {score:.1f}/100 ({severity['label']}); "
            f"limit {config.max_severity_score:.1f}"
        ),
    )


def _percentile_latency_check(
    name: str,
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    threshold: float,
    percentile: int,
) -> GateCheck:
    base = getattr(baseline.step_stats, f"p{percentile}_ms")
    cand = getattr(candidate.step_stats, f"p{percentile}_ms")
    pct = _pct_change(base, cand)
    if pct is None:
        return GateCheck(
            name=name,
            status="unknown",
            baseline=base,
            candidate=cand,
            threshold=threshold,
            unit="%",
            detail=f"Baseline p{percentile} latency is zero or unavailable.",
        )
    passed = pct <= threshold
    return GateCheck(
        name=name,
        status="passed" if passed else "failed",
        baseline=base,
        candidate=cand,
        delta=cand - base,
        pct_change=pct,
        threshold=threshold,
        unit="%",
        detail=(
            f"p{percentile} step time {_fmt(base, 'ms')} -> {_fmt(cand, 'ms')} "
            f"({pct:+.2f}%, limit +{threshold:.2f}%)"
        ),
    )


def _kernel_count_check(
    kernel_deltas: Iterable[KernelDelta], config: GateConfig
) -> GateCheck:
    if config.max_kernel_regressions is None:
        return GateCheck(
            name="kernel_count", status="skipped", detail="No count limit configured."
        )
    regressions = [
        item
        for item in kernel_deltas
        if item.status in {"regression", "new"}
        and item.delta_ms >= config.kernel_min_regression_ms
    ]
    count = len(regressions)
    passed = count <= config.max_kernel_regressions
    return GateCheck(
        name="kernel_count",
        status="passed" if passed else "failed",
        baseline=None,
        candidate=float(count),
        delta=float(count),
        threshold=float(config.max_kernel_regressions),
        unit=" kernels",
        detail=(
            f"{count} kernel regression(s) exceeded the minimum delta "
            f"(limit {config.max_kernel_regressions})"
        ),
    )


def _vram_check(baseline: TraceMetrics, candidate: TraceMetrics, config: GateConfig) -> GateCheck:
    base = baseline.peak_vram_gb
    cand = candidate.peak_vram_gb
    if base is None or cand is None:
        return GateCheck(
            name="vram",
            status="unknown",
            baseline=base,
            candidate=cand,
            threshold=config.max_vram_increase_pct,
            unit="%",
            detail="Peak VRAM is unavailable in at least one trace (no memory snapshots).",
        )
    pct = _pct_change(base, cand)
    if pct is None:
        return GateCheck(
            name="vram",
            status="unknown",
            baseline=base,
            candidate=cand,
            threshold=config.max_vram_increase_pct,
            unit="%",
            detail="Baseline peak VRAM is zero; cannot compute a relative delta.",
        )
    passed = pct <= config.max_vram_increase_pct
    return GateCheck(
        name="vram",
        status="passed" if passed else "failed",
        baseline=base,
        candidate=cand,
        delta=cand - base,
        pct_change=pct,
        threshold=config.max_vram_increase_pct,
        unit="%",
        detail=(
            f"Peak VRAM {_fmt(base, 'GB')} -> {_fmt(cand, 'GB')} "
            f"({pct:+.2f}%, limit +{config.max_vram_increase_pct:.2f}%)"
        ),
    )


def _kernel_check(
    kernel_deltas: Iterable[KernelDelta], config: GateConfig
) -> GateCheck:
    regressions = [
        item
        for item in kernel_deltas
        if item.status in {"regression", "new"}
        and item.delta_ms >= config.kernel_min_regression_ms
    ]
    if not regressions:
        return GateCheck(
            name="kernel",
            status="passed",
            threshold=config.max_kernel_regression_pct,
            unit="%",
            detail="No kernel regression exceeded the minimum absolute delta.",
        )

    worst_pct = max((item.pct_change for item in regressions if item.pct_change is not None), default=None)
    worst_delta_item = max(regressions, key=lambda item: item.delta_ms)
    worst_delta = worst_delta_item.delta_ms
    pct_failed = worst_pct is not None and worst_pct > config.max_kernel_regression_pct
    new_failed = any(item.status == "new" for item in regressions)
    delta_failed = worst_delta > config.max_kernel_regression_ms
    passed = not (pct_failed or new_failed or delta_failed)
    reasons: list[str] = []
    if pct_failed:
        reasons.append(f"worst relative regression {worst_pct:+.2f}%")
    if new_failed:
        reasons.append("new kernel(s) appeared")
    if delta_failed:
        reasons.append(f"worst absolute regression {worst_delta:+.2f} ms")
    detail = (
        f"{len(regressions)} kernel regression(s); "
        + ("; ".join(reasons) if reasons else "within thresholds")
        + f" (limits: {config.max_kernel_regression_pct:.2f}% / "
        f"{config.max_kernel_regression_ms:.2f} ms)"
    )
    return GateCheck(
        name="kernel",
        status="passed" if passed else "failed",
        baseline=None,
        candidate=worst_delta,
        delta=worst_delta,
        pct_change=worst_pct,
        threshold=config.max_kernel_regression_pct,
        unit="%",
        detail=detail,
    )


def _gpu_active_check(
    baseline: TraceMetrics, candidate: TraceMetrics, config: GateConfig
) -> GateCheck:
    if config.max_gpu_active_decrease_pp is None:
        return GateCheck(name="gpu_active", status="skipped", detail="No threshold configured.")
    base = baseline.gpu_active_pct
    cand = candidate.gpu_active_pct
    delta = cand - base
    passed = delta >= -config.max_gpu_active_decrease_pp
    return GateCheck(
        name="gpu_active",
        status="passed" if passed else "failed",
        baseline=base,
        candidate=cand,
        delta=delta,
        threshold=config.max_gpu_active_decrease_pp,
        unit="pp",
        detail=(
            f"GPU active {_fmt(base, '%')} -> {_fmt(cand, '%')} "
            f"({delta:+.2f} pp, max decrease {config.max_gpu_active_decrease_pp:.2f} pp)"
        ),
    )


def _cpu_idle_check(
    baseline: TraceMetrics, candidate: TraceMetrics, config: GateConfig
) -> GateCheck:
    if config.max_cpu_idle_increase_pp is None:
        return GateCheck(name="cpu_idle", status="skipped", detail="No threshold configured.")
    base = baseline.cpu_idle_bubble_pct
    cand = candidate.cpu_idle_bubble_pct
    delta = cand - base
    passed = delta <= config.max_cpu_idle_increase_pp
    return GateCheck(
        name="cpu_idle",
        status="passed" if passed else "failed",
        baseline=base,
        candidate=cand,
        delta=delta,
        threshold=config.max_cpu_idle_increase_pp,
        unit="pp",
        detail=(
            f"CPU idle bubble {_fmt(base, '%')} -> {_fmt(cand, '%')} "
            f"({delta:+.2f} pp, max increase {config.max_cpu_idle_increase_pp:.2f} pp)"
        ),
    )


def build_gate(
    baseline: TraceMetrics,
    candidate: TraceMetrics,
    kernel_deltas: Iterable[KernelDelta],
    config: GateConfig | None = None,
) -> GateResult:
    """Evaluate all enabled checks and return a CI-friendly result."""

    cfg = config or GateConfig()
    checks: list[GateCheck] = []
    if "latency" in cfg.fail_on:
        checks.append(_latency_check(baseline, candidate, cfg))
        if cfg.max_step_time_ms is not None:
            checks.append(_absolute_latency_check(baseline, candidate, cfg))
        if cfg.max_p95_latency_increase_pct is not None:
            checks.append(
                _percentile_latency_check(
                    "latency_p95",
                    baseline,
                    candidate,
                    cfg.max_p95_latency_increase_pct,
                    95,
                )
            )
        if cfg.max_p99_latency_increase_pct is not None:
            checks.append(
                _percentile_latency_check(
                    "latency_p99",
                    baseline,
                    candidate,
                    cfg.max_p99_latency_increase_pct,
                    99,
                )
            )
    if "vram" in cfg.fail_on:
        checks.append(_vram_check(baseline, candidate, cfg))
    if "kernel" in cfg.fail_on:
        checks.append(_kernel_check(kernel_deltas, cfg))
        if cfg.max_kernel_regressions is not None:
            checks.append(_kernel_count_check(kernel_deltas, cfg))
    if "gpu_active" in cfg.fail_on:
        checks.append(_gpu_active_check(baseline, candidate, cfg))
    if "cpu_idle" in cfg.fail_on:
        checks.append(_cpu_idle_check(baseline, candidate, cfg))
    if "severity" in cfg.fail_on:
        checks.append(_severity_check(baseline, candidate, kernel_deltas, cfg))

    failures = [check.name for check in checks if check.status == "failed"]
    passed = not failures
    return GateResult(
        passed=passed,
        exit_code=0 if passed else 1,
        checks=checks,
        failures=failures,
        config=cfg.to_dict(),
        generated_at=datetime.now(timezone.utc),
    )
