export type Severity = "critical" | "warning" | "info";
export type DeltaStatus =
  | "regression"
  | "improvement"
  | "unchanged"
  | "unknown"
  | "new"
  | "removed";
export type CheckStatus = "passed" | "failed" | "skipped" | "unknown";

export interface TimelineEvent {
  ts: number;
  dur: number;
  name: string;
  cat: string;
  pid?: number | null;
  tid?: number | null;
  stream?: number | null;
  device?: number | null;
}

export interface KernelStat {
  name: string;
  key?: string;
  family?: string;
  count: number;
  total_ms: number;
  mean_ms: number;
  min_ms: number;
  max_ms: number;
  pct_gpu_time: number;
}

export interface StepStats {
  count: number;
  total_ms: number;
  mean_ms: number;
  median_ms: number;
  p90_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
  source: "profiler_step" | "trace_span";
}

export interface TraceMetrics {
  trace_name?: string | null;
  schema_version?: number | null;
  distributed_info?: Record<string, unknown> | null;
  device_properties?: Record<string, unknown>[] | null;
  event_count: number;
  parse_error_count: number;
  parse_errors: string[];
  trace_sha256?: string | null;
  file_size_bytes?: number | null;
  trace_start_ts: number;
  trace_span_ms: number;
  step_stats: StepStats;
  gpu_active_pct: number;
  gpu_busy_ms: number;
  cpu_idle_bubble_pct: number;
  cpu_busy_ms: number;
  peak_vram_gb?: number | null;
  peak_reserved_gb?: number | null;
  fragmentation_pct?: number | null;
  fragmentation_spike_pp?: number | null;
  total_kernel_ms: number;
  kernel_count: number;
  throughput_steps_per_s: number;
  gpu_efficiency_pct: number;
  kernels: KernelStat[];
  memcpy_total_ms: number;
  h2d_ms: number;
  dtoh_ms: number;
  dtod_ms: number;
  memcpy_count: number;
  memcpy_bandwidth_gbps: number;
  h2d_count: number;
  dtoh_count: number;
  dtod_count: number;
  sync_ms: number;
  sync_count: number;
  sync_top_names: string[];
  dataloader_ms: number;
  dataloader_count: number;
  dataloader_max_ms: number;
  dataloader_top_names: string[];
  runtime_launch_count: number;
  timeline: TimelineEvent[];
  timeline_total_events: number;
  warnings: string[];
}

export interface AdvisorFinding {
  id: string;
  severity: Severity;
  category: string;
  title: string;
  detail: string;
  recommendation: string;
  observed?: number | null;
  threshold?: number | null;
  evidence: Record<string, unknown>;
}

export interface AdvisorReport {
  findings: AdvisorFinding[];
  critical_count: number;
  warning_count: number;
  info_count: number;
  config: Record<string, unknown>;
}

export interface MetricDelta {
  key: string;
  label: string;
  baseline?: number | null;
  candidate?: number | null;
  delta?: number | null;
  pct_change?: number | null;
  unit: string;
  higher_is_worse: boolean;
  status: DeltaStatus;
  decimals: number;
}

export interface KernelDelta {
  name: string;
  key?: string;
  family?: string;
  baseline_ms: number;
  candidate_ms: number;
  delta_ms: number;
  pct_change?: number | null;
  baseline_count: number;
  candidate_count: number;
  status: DeltaStatus;
}

export interface GateCheck {
  name: string;
  status: CheckStatus;
  baseline?: number | null;
  candidate?: number | null;
  delta?: number | null;
  pct_change?: number | null;
  threshold?: number | null;
  unit: string;
  detail: string;
}

export interface GateResult {
  passed: boolean;
  exit_code: number;
  checks: GateCheck[];
  failures: string[];
  config: Record<string, unknown>;
  generated_at: string;
}

export interface SeverityReport {
  score: number;
  label: string;
  components: Record<string, number>;
  kernel_regression_ms: number;
  kernel_regression_count: number;
}

export interface DiffResult {
  schema_version?: string;
  baseline_id?: string | null;
  candidate_id?: string | null;
  baseline_name?: string | null;
  candidate_name?: string | null;
  trace_sha256?: string | null;
  metrics: MetricDelta[];
  kernel_regressions: KernelDelta[];
  kernel_improvements: KernelDelta[];
  new_kernels: KernelDelta[];
  removed_kernels: KernelDelta[];
  kernel_regression_count: number;
  advisor: AdvisorReport;
  new_findings: AdvisorFinding[];
  resolved_findings: AdvisorFinding[];
  gate?: GateResult | null;
  severity: SeverityReport;
  summary: string;
  generated_at: string;
}

export interface TraceSummary {
  schema_version?: string;
  id: string;
  filename: string;
  size_bytes: number;
  created_at: string;
  metrics: TraceMetrics;
  advisor: AdvisorReport;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  python: string;
  pandas: string;
  numpy: string;
  fastapi: string;
  nvml_available: boolean;
  upload_limit_mb: number;
  trace_store_size: number;
}

export interface GpuSample {
  timestamp: string;
  epoch: number;
  index: number;
  name: string;
  utilization_gpu_pct?: number | null;
  utilization_memory_pct?: number | null;
  memory_used_mb?: number | null;
  memory_total_mb?: number | null;
  power_w?: number | null;
  temperature_c?: number | null;
  clock_sm_mhz?: number | null;
  clock_mem_mhz?: number | null;
  pcie_rx_mb_s?: number | null;
  pcie_tx_mb_s?: number | null;
}

export interface GpuCollectionResponse {
  available: boolean;
  device_count: number;
  samples: GpuSample[];
  error?: string | null;
}

export interface UploadResponse {
  summary: TraceSummary;
  progress?: number;
}