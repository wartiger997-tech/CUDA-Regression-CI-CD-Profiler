"""Public Pydantic models shared by the analyzer, API, CLI and dashboard."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["critical", "warning", "info"]
DeltaStatus = Literal["regression", "improvement", "unchanged", "unknown", "new", "removed"]
CheckStatus = Literal["passed", "failed", "skipped", "unknown"]


class StrictModel(BaseModel):
    """Base model with a stable, JSON-friendly configuration."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class TimelineEvent(StrictModel):
    """A bounded, deterministic sample of trace events for the Gantt view."""

    ts: float = Field(description="Event start timestamp (microseconds, trace clock).")
    dur: float = Field(description="Event duration (microseconds).")
    name: str
    cat: str
    pid: int | None = None
    tid: int | None = None
    stream: int | None = None
    device: int | None = None


class KernelStat(StrictModel):
    name: str
    key: str = ""
    family: str = "other"
    count: int
    total_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    pct_gpu_time: float = Field(description="Kernel total time / GPU union-busy time * 100.")


class StepStats(StrictModel):
    count: int
    total_ms: float
    mean_ms: float
    median_ms: float
    p90_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    source: Literal["profiler_step", "trace_span"] = Field(
        description="Whether steps came from ProfilerStep annotations or the whole trace span."
    )


class SeverityReport(StrictModel):
    score: float
    label: str
    components: dict[str, float] = Field(default_factory=dict)
    kernel_regression_ms: float = 0.0
    kernel_regression_count: int = 0


class TraceMetrics(StrictModel):
    trace_name: str | None = None
    schema_version: int | None = None
    distributed_info: dict[str, Any] | None = None
    device_properties: list[dict[str, Any]] | None = None

    event_count: int
    parse_error_count: int
    parse_errors: list[str] = Field(default_factory=list)
    trace_sha256: str | None = None
    file_size_bytes: int | None = None

    trace_start_ts: float
    trace_span_ms: float
    step_stats: StepStats

    gpu_active_pct: float
    gpu_busy_ms: float
    cpu_idle_bubble_pct: float
    cpu_busy_ms: float

    peak_vram_gb: float | None = None
    peak_reserved_gb: float | None = None
    fragmentation_pct: float | None = None
    fragmentation_spike_pp: float | None = None

    total_kernel_ms: float
    kernel_count: int
    kernels: list[KernelStat] = Field(default_factory=list)

    throughput_steps_per_s: float = 0.0
    gpu_efficiency_pct: float = 0.0

    memcpy_total_ms: float = 0.0
    h2d_ms: float = 0.0
    dtoh_ms: float = 0.0
    dtod_ms: float = 0.0
    memcpy_count: int = 0
    h2d_count: int = 0
    dtoh_count: int = 0
    dtod_count: int = 0
    memcpy_bytes: float = 0.0
    memcpy_bandwidth_gbps: float = 0.0

    sync_ms: float = 0.0
    sync_count: int = 0
    sync_top_names: list[str] = Field(default_factory=list)

    dataloader_ms: float = 0.0
    dataloader_count: int = 0
    dataloader_max_ms: float = 0.0
    dataloader_top_names: list[str] = Field(default_factory=list)

    runtime_launch_count: int = 0
    timeline: list[TimelineEvent] = Field(default_factory=list)
    timeline_total_events: int = 0
    warnings: list[str] = Field(default_factory=list)

    def top_kernels(self, n: int = 10) -> list[KernelStat]:
        return self.kernels[:n]


class AdvisorFinding(StrictModel):
    id: str
    severity: Severity
    category: str
    title: str
    detail: str
    recommendation: str
    observed: float | None = None
    threshold: float | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class AdvisorReport(StrictModel):
    findings: list[AdvisorFinding] = Field(default_factory=list)
    critical_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    config: dict[str, Any] = Field(default_factory=dict)


class MetricDelta(StrictModel):
    key: str
    label: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    pct_change: float | None
    unit: str
    higher_is_worse: bool
    status: DeltaStatus
    decimals: int = 2


class KernelDelta(StrictModel):
    name: str
    key: str = ""
    family: str = "other"
    baseline_ms: float
    candidate_ms: float
    delta_ms: float
    pct_change: float | None
    baseline_count: int
    candidate_count: int
    status: DeltaStatus


class GateCheck(StrictModel):
    name: str
    status: CheckStatus
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None
    pct_change: float | None = None
    threshold: float | None = None
    unit: str = ""
    detail: str = ""


class GateResult(StrictModel):
    passed: bool
    exit_code: int
    checks: list[GateCheck] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    generated_at: datetime


class DiffResult(StrictModel):
    schema_version: str = "1.1.0"
    baseline_id: str | None = None
    candidate_id: str | None = None
    baseline_name: str | None = None
    candidate_name: str | None = None
    trace_sha256: str | None = None
    metrics: list[MetricDelta] = Field(default_factory=list)
    kernel_regressions: list[KernelDelta] = Field(default_factory=list)
    kernel_improvements: list[KernelDelta] = Field(default_factory=list)
    new_kernels: list[KernelDelta] = Field(default_factory=list)
    removed_kernels: list[KernelDelta] = Field(default_factory=list)
    kernel_regression_count: int = 0
    advisor: AdvisorReport = Field(default_factory=AdvisorReport)
    new_findings: list[AdvisorFinding] = Field(default_factory=list)
    resolved_findings: list[AdvisorFinding] = Field(default_factory=list)
    gate: GateResult | None = None
    severity: SeverityReport = Field(default_factory=lambda: SeverityReport(score=0.0, label="none"))
    summary: str = ""
    generated_at: datetime


class TraceSummary(StrictModel):
    schema_version: str = "1.1.0"
    id: str
    filename: str
    size_bytes: int
    created_at: datetime
    metrics: TraceMetrics
    advisor: AdvisorReport


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    schema_version: str
    version: str
    python: str
    pandas: str
    numpy: str
    fastapi: str
    nvml_available: bool
    upload_limit_mb: int
    trace_store_size: int
    store_backend: str


class ConfigResponse(StrictModel):
    schema_version: str
    upload_limit_mb: int
    trace_store_ttl_seconds: int
    trace_store_max_entries: int
    cors_origins: list[str]
    advisor: dict[str, Any]
    gate_defaults: dict[str, Any]
    store_backend: str


class GpuSample(StrictModel):
    timestamp: str
    epoch: float
    index: int
    name: str
    utilization_gpu_pct: float | None = None
    utilization_memory_pct: float | None = None
    memory_used_mb: float | None = None
    memory_total_mb: float | None = None
    power_w: float | None = None
    temperature_c: float | None = None
    clock_sm_mhz: float | None = None
    clock_mem_mhz: float | None = None
    pcie_rx_mb_s: float | None = None
    pcie_tx_mb_s: float | None = None


class GpuCollectionResponse(StrictModel):
    available: bool
    device_count: int
    samples: list[GpuSample] = Field(default_factory=list)
    error: str | None = None