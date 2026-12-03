"use client";

import { Activity, Cpu, Flame, Gauge, MemoryStick, Timer } from "lucide-react";
import { motion } from "framer-motion";
import CountUp from "./ui/count-up";
import DeltaBadge from "./ui/delta-badge";
import { formatDelta } from "@/lib/format";
import type { MetricDelta } from "@/lib/types";

const KPI_CONFIG = [
  {
    key: "step_time_ms",
    label: "Step Time",
    icon: Timer,
    accent: "from-cyan-400/20 to-cyan-400/0",
    ring: "ring-cyan-400/20",
    text: "text-cyan-300",
    unit: "ms",
    decimals: 2,
  },
  {
    key: "gpu_active_pct",
    label: "GPU Active",
    icon: Gauge,
    accent: "from-emerald-400/20 to-emerald-400/0",
    ring: "ring-emerald-400/20",
    text: "text-emerald-300",
    unit: "%",
    decimals: 1,
  },
  {
    key: "cpu_idle_bubble_pct",
    label: "CPU Idle Bubble",
    icon: Cpu,
    accent: "from-amber-400/20 to-amber-400/0",
    ring: "ring-amber-400/20",
    text: "text-amber-300",
    unit: "%",
    decimals: 1,
  },
  {
    key: "peak_vram_gb",
    label: "Peak VRAM",
    icon: MemoryStick,
    accent: "from-violet-400/20 to-violet-400/0",
    ring: "ring-violet-400/20",
    text: "text-violet-300",
    unit: "GB",
    decimals: 2,
  },
  {
    key: "kernel_regressions",
    label: "Kernel Regressions",
    icon: Flame,
    accent: "from-rose-400/20 to-rose-400/0",
    ring: "ring-rose-400/20",
    text: "text-rose-300",
    unit: "",
    decimals: 0,
  },
  {
    key: "throughput_steps_per_s",
    label: "Throughput",
    icon: Activity,
    accent: "from-sky-400/20 to-sky-400/0",
    ring: "ring-sky-400/20",
    text: "text-sky-300",
    unit: "steps/s",
    decimals: 2,
  },
  {
    key: "gpu_efficiency_pct",
    label: "GPU Efficiency",
    icon: Gauge,
    accent: "from-teal-400/20 to-teal-400/0",
    ring: "ring-teal-400/20",
    text: "text-teal-300",
    unit: "%",
    decimals: 1,
  },
] as const;

export default function KpiGrid({
  metrics,
  kernelRegressions,
}: {
  metrics: MetricDelta[];
  kernelRegressions: number;
}) {
  const byKey = new Map(metrics.map((metric) => [metric.key, metric]));
  const cards = KPI_CONFIG.map((config) => {
    if (config.key === "kernel_regressions") {
      return {
        ...config,
        metric: undefined,
        value: kernelRegressions,
        baseline: null,
        candidate: kernelRegressions,
        delta: null,
        pct: null,
        status: kernelRegressions > 0 ? ("regression" as const) : ("unchanged" as const),
      };
    }
    const metric = byKey.get(config.key);
    return {
      ...config,
      metric,
      value: metric?.candidate ?? null,
      baseline: metric?.baseline ?? null,
      candidate: metric?.candidate ?? null,
      delta: metric?.delta ?? null,
      pct: metric?.pct_change ?? null,
      status: metric?.status ?? ("unknown" as const),
    };
  });

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      {cards.map((card, index) => {
        const Icon = card.icon;
        const isKernel = card.key === "kernel_regressions";
        return (
          <motion.article
            key={card.key}
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: "-40px" }}
            transition={{ duration: 0.45, delay: index * 0.06, ease: [0.16, 1, 0.3, 1] }}
            whileHover={{ y: -3 }}
            className="glass group relative overflow-hidden rounded-2xl p-4"
          >
            <div
              className={`pointer-events-none absolute inset-0 bg-gradient-to-br ${card.accent} opacity-0 transition-opacity duration-500 group-hover:opacity-100`}
            />
            <div className="relative flex items-start justify-between gap-2">
              <span
                className={`flex h-9 w-9 items-center justify-center rounded-xl bg-white/[0.05] ring-1 ring-inset ${card.ring}`}
              >
                <Icon className={`h-4 w-4 ${card.text}`} />
              </span>
              {!isKernel && card.metric && (
                <DeltaBadge status={card.status} compact>
                  {card.pct !== null && card.pct !== undefined
                    ? `${card.pct > 0 ? "+" : ""}${card.pct.toFixed(1)}%`
                    : undefined}
                </DeltaBadge>
              )}
              {isKernel && (
                <DeltaBadge status={card.status} compact>
                  {kernelRegressions > 0 ? "action needed" : "clean"}
                </DeltaBadge>
              )}
            </div>

            <div className="relative mt-4">
              <p className="text-[11px] uppercase tracking-[0.16em] text-slate-500">{card.label}</p>
              <div className="mt-1 flex items-baseline gap-1">
                <CountUp
                  value={card.value}
                  decimals={card.decimals}
                  className="text-2xl font-semibold tracking-tight text-white"
                />
                {card.unit && <span className="text-xs text-slate-500">{card.unit}</span>}
              </div>
              <div className="mt-2 flex items-center gap-2 text-[11px] text-slate-500">
                {isKernel ? (
                  <span>{kernelRegressions === 0 ? "no regressions" : "review hotspot table"}</span>
                ) : (
                  <>
                    <span>base {card.baseline?.toFixed(card.decimals) ?? "n/a"}</span>
                    <span className="h-1 w-1 rounded-full bg-slate-700" />
                    <span className={card.status === "regression" ? "text-rose-300" : card.status === "improvement" ? "text-emerald-300" : ""}>
                      {card.delta !== null && card.delta !== undefined
                        ? formatDelta(card.delta, card.unit, card.decimals)
                        : "no delta"}
                    </span>
                  </>
                )}
              </div>
            </div>
          </motion.article>
        );
      })}
    </div>
  );
}