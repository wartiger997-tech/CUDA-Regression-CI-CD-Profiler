import type {
  AdvisorFinding,
  AdvisorReport,
  DiffResult,
  GateResult,
  KernelDelta,
  KernelStat,
  MetricDelta,
  TimelineEvent,
  TraceMetrics,
} from "./types";

const KERNEL_NAMES = [
  "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>>",
  "void gemm::Kernel<gemm::GemmConfig<64, 64, 32, 4, 4, 4, 2>>",
  "void at::native::batch_norm_collect_statistics_kernel",
  "void cudnn::detail::implicit_convolve_sgemm",
  "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>",
];

function makeTimeline(regression: number, steps = 8): TimelineEvent[] {
  const events: TimelineEvent[] = [];
  let t = 0;
  for (let step = 1; step <= steps; step += 1) {
    const duration = 12_000;
    events.push({
      ts: t,
      dur: duration,
      name: `ProfilerStep#${step}`,
      cat: "user_annotation",
      tid: 1,
    });
    events.push({
      ts: t,
      dur: 900,
      name: "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__",
      cat: "user_annotation",
      tid: 1,
    });
    events.push({ ts: t + 1000, dur: 500, name: "aten::linear", cat: "cpu_op", tid: 1 });
    events.push({ ts: t + 1600, dur: 120, name: "aten::relu_", cat: "cpu_op", tid: 1 });
    events.push({
      ts: t + 800,
      dur: 180 * regression,
      name: "Memcpy HtoD (Pinned -> Device)",
      cat: "gpu_memcpy",
      tid: 7,
      stream: 7,
    });
    events.push({
      ts: t + duration - 250,
      dur: 90,
      name: "cudaStreamSynchronize",
      cat: "cuda_runtime",
      tid: 1,
    });
    let kernelStart = t + 1900;
    [2600, 900, 1800, 700, 1200].forEach((base, index) => {
      const dur = base * regression;
      events.push({
        ts: kernelStart,
        dur,
        name: KERNEL_NAMES[index],
        cat: "kernel",
        tid: 7,
        stream: 7,
      });
      kernelStart += dur + 20;
    });
    events.push({
      ts: t + duration - 10,
      dur: 0.001,
      name: "[memory]",
      cat: "gpu_user_annotation",
      tid: 7,
    });
    t += duration;
  }
  return events;
}

function kernels(regression: number, extra = 0): KernelStat[] {
  const base = [10.4, 7.1, 4.8, 3.6, 2.8];
  const rows = KERNEL_NAMES.map((name, index) => {
    const total = base[index] * regression;
    return {
      name,
      count: 8,
      total_ms: total,
      mean_ms: total / 8,
      min_ms: total / 8 - 0.1,
      max_ms: total / 8 + 0.2,
      pct_gpu_time: (total / 34) * 100,
    };
  });
  if (extra > 0) {
    rows.push({
      name: "void candidate::quantized_matmul_kernel<float, 4, 4>",
      count: 8,
      total_ms: extra,
      mean_ms: extra / 8,
      min_ms: extra / 8 - 0.05,
      max_ms: extra / 8 + 0.1,
      pct_gpu_time: (extra / 34) * 100,
    });
  }
  return rows.sort((a, b) => b.total_ms - a.total_ms);
}

function metrics(regression: number, candidate: boolean): TraceMetrics {
  const totalKernel = 28.7 * regression + (candidate ? 1.2 : 0);
  return {
    trace_name: candidate ? "candidate-pr-1234.json" : "baseline-main.json",
    schema_version: 1,
    event_count: candidate ? 18_422 : 18_101,
    parse_error_count: 0,
    parse_errors: [],
    trace_start_ts: 1000,
    trace_span_ms: 96,
    step_stats: {
      count: 8,
      total_ms: candidate ? 103.2 : 96,
      mean_ms: candidate ? 12.9 : 12,
      median_ms: candidate ? 12.8 : 12,
      p90_ms: candidate ? 13.6 : 12.3,
      p99_ms: candidate ? 14.8 : 12.5,
      min_ms: candidate ? 12.2 : 11.8,
      max_ms: candidate ? 15.1 : 12.7,
      source: "profiler_step",
    },
    gpu_active_pct: candidate ? 64.2 : 61.8,
    gpu_busy_ms: candidate ? 66.3 : 59.4,
    cpu_idle_bubble_pct: candidate ? 21.7 : 18.4,
    cpu_busy_ms: candidate ? 80.8 : 78.3,
    peak_vram_gb: candidate ? 3.42 : 3.21,
    peak_reserved_gb: candidate ? 4.12 : 3.88,
    fragmentation_pct: candidate ? 17.0 : 15.2,
    fragmentation_spike_pp: candidate ? 4.1 : 2.8,
    total_kernel_ms: totalKernel,
    kernel_count: candidate ? 6 : 5,
    throughput_steps_per_s: candidate ? 7.75 : 8.33,
    gpu_efficiency_pct: candidate ? 34.0 : 29.9,
    kernels: kernels(regression, candidate ? 1.2 : 0),
    memcpy_total_ms: candidate ? 2.84 : 2.61,
    h2d_ms: candidate ? 2.84 : 2.61,
    dtoh_ms: 0,
    dtod_ms: 0,
    memcpy_count: 8,
    memcpy_bandwidth_gbps: candidate ? 18.4 : 17.1,
    h2d_count: 8,
    dtoh_count: 0,
    dtod_count: 0,
    sync_ms: candidate ? 1.44 : 1.31,
    sync_count: 8,
    sync_top_names: ["cudaStreamSynchronize"],
    dataloader_ms: candidate ? 7.2 : 6.9,
    dataloader_count: 8,
    dataloader_max_ms: candidate ? 1.1 : 0.9,
    dataloader_top_names: ["enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__"],
    runtime_launch_count: 64,
    timeline: makeTimeline(regression),
    timeline_total_events: 18_101,
    warnings: [],
  };
}

const baselineMetrics = metrics(1, false);
const candidateMetrics = metrics(1.18, true);

const metric = (
  key: string,
  label: string,
  baseline: number,
  candidate: number,
  unit: string,
  higherIsWorse: boolean,
  decimals = 2,
): MetricDelta => {
  const delta = candidate - baseline;
  const pct = baseline === 0 ? null : (delta / Math.abs(baseline)) * 100;
  const status =
    Math.abs(delta) < 1e-9 ? "unchanged" : higherIsWorse ? (delta > 0 ? "regression" : "improvement") : delta > 0 ? "improvement" : "regression";
  return { key, label, baseline, candidate, delta, pct_change: pct, unit, higher_is_worse: higherIsWorse, status, decimals };
};

const metricsDelta: MetricDelta[] = [
  metric("step_time_ms", "Step Time (mean)", 12, 12.9, "ms", true, 3),
  metric("step_p99_ms", "Step Time (p99)", 12.5, 14.8, "ms", true, 3),
  metric("gpu_active_pct", "GPU Active", 61.8, 64.2, "%", false),
  metric("cpu_idle_bubble_pct", "CPU Idle Bubble", 18.4, 21.7, "%", true),
  metric("peak_vram_gb", "Peak VRAM", 3.21, 3.42, "GB", true, 3),
  metric("total_kernel_ms", "Total Kernel Time", 28.7, 35.06, "ms", true, 3),
];

const kernel = (
  name: string,
  baseline: number,
  candidate: number,
  status: KernelDelta["status"],
): KernelDelta => ({
  name,
  baseline_ms: baseline,
  candidate_ms: candidate,
  delta_ms: candidate - baseline,
  pct_change: baseline === 0 ? null : ((candidate - baseline) / baseline) * 100,
  baseline_count: 8,
  candidate_count: 8,
  status,
});

const regressions: KernelDelta[] = [
  kernel(KERNEL_NAMES[0], 10.4, 12.27, "regression"),
  kernel(KERNEL_NAMES[1], 7.1, 8.38, "regression"),
  kernel("void candidate::quantized_matmul_kernel<float, 4, 4>", 0, 1.2, "new"),
  kernel(KERNEL_NAMES[3], 3.6, 4.25, "regression"),
  kernel(KERNEL_NAMES[2], 4.8, 5.66, "regression"),
  kernel(KERNEL_NAMES[4], 2.8, 3.3, "regression"),
];

const improvements: KernelDelta[] = [
  kernel("void at::native::fused_bias_gelu_kernel", 2.4, 1.1, "improvement"),
];

const finding = (
  id: string,
  severity: AdvisorFinding["severity"],
  category: string,
  title: string,
  detail: string,
  recommendation: string,
  observed: number,
  threshold: number,
): AdvisorFinding => ({
  id,
  severity,
  category,
  title,
  detail,
  recommendation,
  observed,
  threshold,
  evidence: {},
});

const advisor: AdvisorReport = {
  findings: [
    finding(
      "dataloader_stall",
      "warning",
      "input_pipeline",
      "DataLoader stall detected",
      "DataLoader-related events consumed 7.20 ms (7.0% of step time); longest event 1.10 ms.",
      "Increase num_workers, enable persistent_workers/prefetch_factor, pin memory, or move CPU preprocessing to the GPU.",
      7.0,
      5.0,
    ),
    finding(
      "h2d_sync_overhead",
      "warning",
      "host_device",
      "Host-to-device / synchronisation overhead",
      "Synchronisation and HtoD copies consumed 4.28 ms (4.1% of step time) across 8 sync call(s) and 8 HtoD copy(ies).",
      "Use pinned memory + non_blocking=True, overlap copies with compute, avoid torch.cuda.synchronize() in the hot loop.",
      4.1,
      3.0,
    ),
    finding(
      "kernel_hotspot",
      "warning",
      "kernel",
      "Dominant CUDA kernel hotspot",
      "vectorized_elementwise_kernel accounts for 35.0% of GPU busy time (12.27 ms over 8 launches).",
      "Profile this kernel with Nsight Compute, consider a fused/optimised implementation, tune block/grid size.",
      35.0,
      30.0,
    ),
  ],
  critical_count: 0,
  warning_count: 3,
  info_count: 0,
  config: {},
};

const newFindings: AdvisorFinding[] = [
  finding(
    "h2d_sync_overhead",
    "warning",
    "host_device",
    "Host-to-device / synchronisation overhead",
    "Synchronisation and HtoD copies consumed 4.28 ms (4.1% of step time).",
    "Use pinned memory + non_blocking=True and overlap copies with compute.",
    4.1,
    3.0,
  ),
];

const gate: GateResult = {
  passed: false,
  exit_code: 1,
  checks: [
    {
      name: "latency",
      status: "failed",
      baseline: 12,
      candidate: 12.9,
      delta: 0.9,
      pct_change: 7.5,
      threshold: 5,
      unit: "%",
      detail: "Mean step time 12.00 ms -> 12.90 ms (+7.50%, limit +5.00%)",
    },
    {
      name: "vram",
      status: "failed",
      baseline: 3.21,
      candidate: 3.42,
      delta: 0.21,
      pct_change: 6.54,
      threshold: 5,
      unit: "%",
      detail: "Peak VRAM 3.21 GB -> 3.42 GB (+6.54%, limit +5.00%)",
    },
    {
      name: "kernel",
      status: "failed",
      baseline: null,
      candidate: 2.078,
      delta: 2.078,
      pct_change: 20,
      threshold: 10,
      unit: "%",
      detail: "6 kernel regression(s); worst relative regression +20.00%; new kernel(s) appeared",
    },
  ],
  failures: ["latency", "vram", "kernel"],
  config: {},
  generated_at: new Date().toISOString(),
};

export const demoDiff: DiffResult = {
  baseline_id: "demo-baseline",
  candidate_id: "demo-candidate",
  baseline_name: "baseline-main.json",
  candidate_name: "candidate-pr-1234.json",
  metrics: metricsDelta,
  kernel_regressions: regressions,
  kernel_improvements: improvements,
  new_kernels: [regressions[2]],
  removed_kernels: [],
  kernel_regression_count: 6,
  advisor,
  new_findings: newFindings,
  resolved_findings: [],
  gate,
  severity: {
    score: 68.4,
    label: "high",
    components: { latency: 30.0, vram: 19.6, kernel: 100.0, cpu_idle: 6.6 },
    kernel_regression_ms: 6.36,
    kernel_regression_count: 6,
  },
  summary:
    "step +7.50% | GPU active +2.40 pp | CPU idle +3.30 pp | VRAM +6.54% | 6 kernel regression(s) | gate FAIL",
  generated_at: new Date().toISOString(),
};

export const demoBaselineMetrics = baselineMetrics;
export const demoCandidateMetrics = candidateMetrics;