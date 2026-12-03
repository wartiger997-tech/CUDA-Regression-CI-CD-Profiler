"use client";

import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  Github,
  Layers,
  LineChart,
  Loader2,
  MemoryStick,
  Play,
  ShieldCheck,
  Sparkles,
  Thermometer,
  UploadCloud,
  X,
  Zap,
} from "lucide-react";
import { AnimatePresence, motion, useReducedMotion, useScroll, useSpring } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import Background from "./background";
import Header, { type HealthState } from "./header";
import UploadPanel from "./upload-panel";
import GateBanner from "./gate-banner";
import KpiGrid from "./kpi-grid";
import GanttTimeline from "./gantt-timeline";
import KernelChart from "./kernel-chart";
import KernelTable from "./kernel-table";
import AdvisorPanel from "./advisor-panel";
import {
  diffTraces,
  fetchGpu,
  fetchHealth,
  listTraces,
  uploadTrace,
  type GateThresholds,
} from "@/lib/api";
import { demoCandidateMetrics, demoDiff } from "@/lib/demo";
import { formatMs, formatNumber, timeAgo } from "@/lib/format";
import type {
  DiffResult,
  GpuCollectionResponse,
  HealthResponse,
  TraceSummary,
} from "@/lib/types";

const fadeUp = {
  hidden: { opacity: 0, y: 22 },
  show: { opacity: 1, y: 0 },
};

export default function Dashboard() {
  const reduced = useReducedMotion();
  const { scrollYProgress } = useScroll();
  const scrollScale = useSpring(scrollYProgress, { stiffness: 140, damping: 30, restDelta: 0.001 });
  const [health, setHealth] = useState<HealthState>("checking");
  const [healthData, setHealthData] = useState<HealthResponse | null>(null);
  const [gpu, setGpu] = useState<GpuCollectionResponse | null>(null);
  const [recent, setRecent] = useState<TraceSummary[]>([]);
  const [baseline, setBaseline] = useState<File | null>(null);
  const [candidate, setCandidate] = useState<File | null>(null);
  const [thresholds, setThresholds] = useState<GateThresholds>({
    maxLatencyIncreasePct: 5,
    maxVramIncreasePct: 5,
    maxKernelRegressionPct: 10,
  });
  const [diff, setDiff] = useState<DiffResult | null>(null);
  const [timeline, setTimeline] = useState(demoCandidateMetrics.timeline);
  const [isDemo, setIsDemo] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((data) => {
        if (cancelled) return;
        setHealthData(data);
        setHealth("online");
        fetchGpu()
          .then((result) => !cancelled && setGpu(result))
          .catch(() => undefined);
        listTraces()
          .then((items) => !cancelled && setRecent(items.slice(0, 5)))
          .catch(() => undefined);
      })
      .catch(() => !cancelled && setHealth("offline"));
    return () => {
      cancelled = true;
    };
  }, []);

  const handleCompare = useCallback(async () => {
    if (!baseline || !candidate || busy) return;
    setBusy(true);
    setError(null);
    setIsDemo(false);
    try {
      const [baseSummary, candSummary] = await Promise.all([
        uploadTrace(baseline),
        uploadTrace(candidate),
      ]);
      const result = await diffTraces(baseSummary.id, candSummary.id, thresholds);
      setDiff(result);
      setTimeline(candSummary.metrics.timeline);
      setRecent((items) => [candSummary, baseSummary, ...items].slice(0, 5));
      requestAnimationFrame(() => {
        document.getElementById("overview")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "comparison failed");
    } finally {
      setBusy(false);
    }
  }, [baseline, candidate, busy, thresholds]);

  const handleDemo = useCallback(() => {
    setDiff(demoDiff);
    setTimeline(demoCandidateMetrics.timeline);
    setIsDemo(true);
    setError(null);
    requestAnimationFrame(() => {
      document.getElementById("overview")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }, []);

  const gpuSample = gpu?.samples?.[0];

  return (
    <div className="relative min-h-screen">
      <Background />
      <motion.div
        aria-hidden
        className="fixed inset-x-0 top-0 z-50 h-0.5 origin-left bg-gradient-to-r from-cyan-400 via-sky-400 to-violet-500"
        style={{ scaleX: scrollScale }}
      />
      <Header health={health} />

      <main className="mx-auto max-w-7xl px-4 pb-20 sm:px-6 lg:px-8">
        {/* Hero */}
        <section className="relative pb-8 pt-14 sm:pt-20">
          <motion.div
            initial={reduced ? false : "hidden"}
            animate="show"
            variants={{ show: { transition: { staggerChildren: 0.08 } } }}
            className="grid gap-10 lg:grid-cols-[1.35fr_0.65fr] lg:items-center"
          >
            <div>
              <motion.div variants={fadeUp} className="flex flex-wrap items-center gap-2">
                <span className="chip border-cyan-300/25 bg-cyan-300/[0.07] text-cyan-300">
                  <ShieldCheck className="h-3 w-3" /> CI regression control
                </span>
                <span className="chip border-violet-300/25 bg-violet-300/[0.07] text-violet-300">
                  <Zap className="h-3 w-3" /> streaming ingestion
                </span>
                <span className="chip border-emerald-300/25 bg-emerald-300/[0.07] text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" /> deterministic gate
                </span>
              </motion.div>

              <motion.h1
                variants={fadeUp}
                className="mt-5 text-balance text-4xl font-semibold leading-[1.05] tracking-tight text-white sm:text-5xl lg:text-6xl"
              >
                PyTorch / CUDA performance,
                <span className="gradient-text block">regression-proof.</span>
              </motion.h1>

              <motion.p
                variants={fadeUp}
                className="mt-5 max-w-2xl text-balance text-base leading-relaxed text-slate-400 sm:text-lg"
              >
                Ingest real <span className="font-mono text-slate-300">torch.profiler</span> traces,
                diff baseline vs candidate with exact kernel deltas, surface DataLoader stalls and
                HtoD sync overhead, and block regressions before they merge.
              </motion.p>

              <motion.div variants={fadeUp} className="mt-7 flex flex-wrap items-center gap-3">
                <a href="#compare" className="btn-primary">
                  <UploadCloud className="h-4 w-4" />
                  Compare traces
                </a>
                <button type="button" onClick={handleDemo} className="btn-ghost">
                  <Play className="h-4 w-4 text-amber-300" />
                  Explore demo
                </button>
                <a
                  href="https://github.com/your-org/CUDA-Regression-CI-CD-Profiler"
                  target="_blank"
                  rel="noreferrer"
                  className="btn-ghost"
                >
                  <Github className="h-4 w-4" />
                  Source
                </a>
              </motion.div>

              <motion.div
                variants={fadeUp}
                className="mt-8 grid max-w-xl grid-cols-3 gap-3 border-t border-white/[0.06] pt-5"
              >
                {[
                  ["200 MB", "streamed traces"],
                  ["10", "kernel regressions"],
                  ["1", "exit-code gate"],
                ].map(([value, label]) => (
                  <div key={label}>
                    <p className="text-lg font-semibold text-white">{value}</p>
                    <p className="text-[10px] uppercase tracking-[0.16em] text-slate-600">{label}</p>
                  </div>
                ))}
              </motion.div>
            </div>

            {/* Live hardware card */}
            <motion.div variants={fadeUp} className="relative">
              <div className="absolute -inset-4 rounded-3xl bg-gradient-to-br from-cyan-500/10 via-transparent to-violet-500/10 blur-2xl" />
              <div className="glass-strong relative overflow-hidden rounded-3xl p-5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="relative flex h-2.5 w-2.5">
                      <span
                        className={`absolute inline-flex h-full w-full rounded-full opacity-60 ${
                          gpu?.available ? "animate-ping bg-emerald-400" : "bg-slate-600"
                        }`}
                      />
                      <span
                        className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                          gpu?.available ? "bg-emerald-400" : "bg-slate-600"
                        }`}
                      />
                    </span>
                    <span className="text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-500">
                      Live hardware
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-slate-600">
                    {health === "online" ? "nvml" : "offline"}
                  </span>
                </div>

                <div className="mt-4 flex items-end justify-between">
                  <div>
                    <p className="max-w-[210px] truncate text-sm font-medium text-white">
                      {gpuSample?.name ?? (gpu?.available ? "NVIDIA GPU" : "No NVML device")}
                    </p>
                    <p className="mt-1 text-[11px] text-slate-500">
                      {gpu?.available ? "utilization / temperature / power" : "start the API on a GPU host"}
                    </p>
                  </div>
                  <Gauge
                    className={`h-8 w-8 ${gpu?.available ? "text-emerald-300" : "text-slate-700"}`}
                  />
                </div>

                <div className="mt-5 grid grid-cols-3 gap-2">
                  {[
                    {
                      icon: Activity,
                      label: "GPU",
                      value: gpuSample?.utilization_gpu_pct,
                      unit: "%",
                      color: "text-cyan-300",
                    },
                    {
                      icon: Thermometer,
                      label: "TEMP",
                      value: gpuSample?.temperature_c,
                      unit: "°C",
                      color: "text-amber-300",
                    },
                    {
                      icon: Zap,
                      label: "POWER",
                      value: gpuSample?.power_w,
                      unit: "W",
                      color: "text-violet-300",
                    },
                  ].map((item) => {
                    const Icon = item.icon;
                    return (
                      <div
                        key={item.label}
                        className="rounded-xl border border-white/[0.06] bg-black/20 p-2.5"
                      >
                        <Icon className={`h-3.5 w-3.5 ${item.color}`} />
                        <p className="mt-2 text-sm font-semibold text-white">
                          {item.value !== null && item.value !== undefined
                            ? formatNumber(item.value, item.unit === "%" ? 0 : 0)
                            : "—"}
                          <span className="ml-0.5 text-[9px] font-normal text-slate-600">
                            {item.unit}
                          </span>
                        </p>
                        <p className="text-[9px] uppercase tracking-wider text-slate-600">
                          {item.label}
                        </p>
                      </div>
                    );
                  })}
                </div>

                <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                  <motion.div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                    initial={{ width: 0 }}
                    animate={{ width: `${gpuSample?.utilization_gpu_pct ?? 0}%` }}
                    transition={{ duration: 1.2, ease: [0.16, 1, 0.3, 1] }}
                  />
                </div>
                <div className="mt-3 flex items-center justify-between text-[10px] text-slate-600">
                  <span className="inline-flex items-center gap-1">
                    <MemoryStick className="h-3 w-3" />
                    {gpuSample?.memory_used_mb !== null && gpuSample?.memory_used_mb !== undefined
                      ? `${formatNumber(gpuSample.memory_used_mb / 1024, 1)} / ${formatNumber(
                          (gpuSample.memory_total_mb ?? 0) / 1024,
                          1,
                        )} GB`
                      : "VRAM n/a"}
                  </span>
                  <span className="font-mono">v{healthData?.version ?? "—"}</span>
                </div>
              </div>
            </motion.div>
          </motion.div>
        </section>

        {error && (
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            className="mb-5 flex items-start gap-3 rounded-xl border border-rose-400/25 bg-rose-400/[0.08] p-4"
          >
            <X className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" />
            <div className="flex-1">
              <p className="text-sm font-medium text-rose-200">Comparison failed</p>
              <p className="mt-0.5 text-xs text-rose-300/80">{error}</p>
            </div>
            <button
              type="button"
              onClick={() => setError(null)}
              className="rounded-md p-1 text-rose-300/60 hover:bg-white/[0.06] hover:text-rose-200"
              aria-label="Dismiss error"
            >
              <X className="h-4 w-4" />
            </button>
          </motion.div>
        )}

        {/* Compare */}
        <div id="compare" className="scroll-mt-24">
          <UploadPanel
            baseline={baseline}
            candidate={candidate}
            onBaseline={(file) => {
              setBaseline(file);
              setIsDemo(false);
            }}
            onCandidate={(file) => {
              setCandidate(file);
              setIsDemo(false);
            }}
            thresholds={thresholds}
            onThresholds={setThresholds}
            onCompare={handleCompare}
            onDemo={handleDemo}
            busy={busy}
          />
        </div>

        {/* Empty state */}
        {!diff && !busy && (
          <section className="mt-10 grid gap-4 lg:grid-cols-3">
            {[
              {
                icon: Database,
                title: "Stream real traces",
                text: "50–200 MB Chrome traces are parsed incrementally with ijson or a dependency-free fallback. Gzip supported.",
                accent: "text-cyan-300",
              },
              {
                icon: LineChart,
                title: "Exact multi-run diff",
                text: "Step time, GPU active %, CPU idle bubble, peak VRAM and top-10 kernel deltas with deterministic ranking.",
                accent: "text-violet-300",
              },
              {
                icon: ShieldCheck,
                title: "Fail the build",
                text: "gpu-prof check exits 1 on latency, VRAM or kernel regressions. Ready for GitHub Actions and any CI.",
                accent: "text-emerald-300",
              },
            ].map((card, index) => {
              const Icon = card.icon;
              return (
                <motion.div
                  key={card.title}
                  initial={{ opacity: 0, y: 16 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.45, delay: index * 0.08 }}
                  className="glass rounded-2xl p-5"
                >
                  <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/[0.05] ring-1 ring-inset ring-white/10">
                    <Icon className={`h-5 w-5 ${card.accent}`} />
                  </span>
                  <h3 className="mt-3 text-sm font-semibold text-white">{card.title}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-500">{card.text}</p>
                </motion.div>
              );
            })}
          </section>
        )}

        {/* Loading skeleton */}
        {busy && (
          <div className="mt-10 space-y-3">
            <div className="h-24 animate-pulse rounded-2xl bg-white/[0.04]" />
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
              {Array.from({ length: 5 }).map((_, index) => (
                <div key={index} className="h-32 animate-pulse rounded-2xl bg-white/[0.04]" />
              ))}
            </div>
            <div className="h-80 animate-pulse rounded-2xl bg-white/[0.04]" />
          </div>
        )}

        {/* Results */}
        <AnimatePresence mode="wait">
          {diff && !busy && (
            <motion.div
              key={isDemo ? "demo" : "real"}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="mt-10 space-y-10"
            >
              {isDemo && (
                <div className="flex items-center gap-2 rounded-xl border border-amber-300/20 bg-amber-300/[0.05] px-4 py-2.5 text-xs text-amber-200">
                  <Sparkles className="h-3.5 w-3.5" />
                  Demo dataset — upload two traces to run the real parser and gate.
                </div>
              )}

              <section id="overview" className="scroll-mt-24 space-y-4">
                <GateBanner
                  gate={diff.gate ?? null}
                  summary={diff.summary}
                  severity={diff.severity}
                />
                <KpiGrid metrics={diff.metrics} kernelRegressions={diff.kernel_regression_count} />
              </section>

              <section id="timeline" className="scroll-mt-24">
                <div className="mb-3 flex items-end justify-between">
                  <div>
                    <p className="section-label">Trace anatomy</p>
                    <h2 className="mt-1 text-xl font-semibold text-white">Execution timeline</h2>
                  </div>
                  <span className="hidden items-center gap-1.5 text-[11px] text-slate-500 sm:inline-flex">
                    <Layers className="h-3.5 w-3.5" />
                    candidate trace
                  </span>
                </div>
                <GanttTimeline events={timeline} />
              </section>

              <section id="kernels" className="scroll-mt-24 space-y-4">
                <div className="flex items-end justify-between">
                  <div>
                    <p className="section-label">Hotspots</p>
                    <h2 className="mt-1 text-xl font-semibold text-white">Kernel regressions</h2>
                  </div>
                  <span className="text-[11px] text-slate-500">
                    {diff.kernel_regression_count} regression(s) · top 10 shown
                  </span>
                </div>
                <div className="grid gap-4 xl:grid-cols-[0.9fr_1.4fr]">
                  <KernelChart
                    regressions={diff.kernel_regressions}
                    improvements={diff.kernel_improvements}
                  />
                  <div className="space-y-4">
                    <KernelTable
                      regressions={diff.kernel_regressions}
                      improvements={diff.kernel_improvements}
                      newKernels={diff.new_kernels}
                      removedKernels={diff.removed_kernels}
                    />
                  </div>
                </div>
              </section>

              <section id="advisor" className="scroll-mt-24">
                <div className="mb-3 flex items-end justify-between">
                  <div>
                    <p className="section-label">Recommendations</p>
                    <h2 className="mt-1 text-xl font-semibold text-white">Bottleneck advisor</h2>
                  </div>
                  <span className="hidden items-center gap-1.5 text-[11px] text-slate-500 sm:inline-flex">
                    <Cpu className="h-3.5 w-3.5" />
                    deterministic rules
                  </span>
                </div>
                <AdvisorPanel
                  advisor={diff.advisor}
                  newFindings={diff.new_findings}
                  resolvedFindings={diff.resolved_findings}
                />
              </section>

              {recent.length > 0 && (
                <section className="glass rounded-2xl p-4">
                  <div className="mb-3 flex items-center justify-between">
                    <div>
                      <p className="section-label">Session</p>
                      <h3 className="mt-1 text-sm font-semibold text-white">Recent traces</h3>
                    </div>
                    <span className="text-[10px] text-slate-600">TTL store</span>
                  </div>
                  <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
                    {recent.map((item) => (
                      <div
                        key={item.id}
                        className="rounded-xl border border-white/[0.06] bg-black/20 p-3"
                      >
                        <p className="truncate text-xs font-medium text-slate-300" title={item.filename}>
                          {item.filename}
                        </p>
                        <p className="mt-1 font-mono text-[10px] text-slate-600">
                          {formatMs(item.metrics.step_stats.mean_ms, 2)} ·{" "}
                          {item.metrics.peak_vram_gb?.toFixed(2) ?? "n/a"} GB
                        </p>
                        <p className="mt-1 text-[9px] uppercase tracking-wider text-slate-700">
                          {timeAgo(item.created_at)}
                        </p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              <div className="flex flex-col items-center gap-2 pt-4 text-center">
                <p className="text-xs text-slate-600">
                  Need the raw verdict in CI?{" "}
                  <code className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    gpu-prof check --baseline base.json --candidate new.json
                  </code>
                </p>
                <a
                  href="#compare"
                  className="inline-flex items-center gap-1 text-[11px] text-cyan-300/80 hover:text-cyan-200"
                >
                  Run another comparison <ArrowRight className="h-3 w-3" />
                </a>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {health === "offline" && (
          <div className="mt-6 flex items-start gap-3 rounded-xl border border-amber-300/20 bg-amber-300/[0.05] p-4 text-xs text-amber-200/80">
            <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin" />
            <p>
              Backend unreachable at{" "}
              <span className="font-mono text-amber-100">
                {process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"}
              </span>
              . Start it with{" "}
              <code className="rounded bg-black/25 px-1 py-0.5 font-mono">gpu-prof serve</code> or
              explore the demo.
            </p>
          </div>
        )}
      </main>

      <footer className="border-t border-white/[0.06] py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-4 text-[11px] text-slate-600 sm:flex-row sm:px-6 lg:px-8">
          <p>
            CUDA CI Profiler · streaming traces · deterministic diffs ·{" "}
            <span className="text-slate-500">exit 1 on regression</span>
          </p>
          <div className="flex items-center gap-4">
            <span className="font-mono">v{healthData?.version ?? "1.0.0"}</span>
            <a href="/docs" className="hover:text-slate-400">
              API docs
            </a>
            <a
              href="https://github.com/your-org/CUDA-Regression-CI-CD-Profiler"
              target="_blank"
              rel="noreferrer"
              className="hover:text-slate-400"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

