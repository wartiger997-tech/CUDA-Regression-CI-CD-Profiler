"use client";

import { Cpu, Layers, Minus, Plus, Zap } from "lucide-react";
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { formatMs } from "@/lib/format";
import type { TimelineEvent } from "@/lib/types";

const COLORS: Record<string, string> = {
  kernel: "bg-cyan-400/80",
  gpu_memcpy: "bg-violet-400/80",
  gpu_memset: "bg-fuchsia-400/80",
  cuda_runtime: "bg-amber-400/80",
  cpu_op: "bg-sky-400/70",
  python_function: "bg-emerald-400/60",
  fwdbwd: "bg-teal-400/60",
  user_annotation: "bg-slate-400/50",
};

function colorFor(cat: string): string {
  if (COLORS[cat]) return COLORS[cat];
  if (cat.startsWith("gpu_")) return "bg-violet-400/70";
  return "bg-slate-400/50";
}

function isGpu(event: TimelineEvent): boolean {
  return event.cat === "kernel" || event.cat.startsWith("gpu_");
}

export default function GanttTimeline({ events }: { events: TimelineEvent[] }) {
  const [zoom, setZoom] = useState(1);
  const [hovered, setHovered] = useState<TimelineEvent | null>(null);

  const { gpu, cpu, min, span, steps, sampled } = useMemo(() => {
    const sorted = [...events].sort((a, b) => a.ts - b.ts);
    const minTs = sorted.length ? sorted[0].ts : 0;
    const maxTs = sorted.length
      ? Math.max(...sorted.map((event) => event.ts + Math.max(event.dur, 0)))
      : 1;
    const total = Math.max(maxTs - minTs, 1);
    const limit = 1400;
    const stride = Math.max(1, Math.ceil(sorted.length / limit));
    const sampledEvents = sorted.filter((_, index) => index % stride === 0);
    return {
      gpu: sampledEvents.filter(isGpu),
      cpu: sampledEvents.filter((event) => !isGpu(event)),
      min: minTs,
      span: total,
      steps: sorted.filter(
        (event) => event.cat === "user_annotation" && event.name.startsWith("ProfilerStep"),
      ),
      sampled: sampledEvents,
    };
  }, [events]);

  if (!events.length) {
    return (
      <div className="glass flex h-56 flex-col items-center justify-center gap-2 rounded-2xl text-sm text-slate-500">
        <Layers className="h-6 w-6 text-slate-600" />
        No timeline events in this trace.
      </div>
    );
  }

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="glass overflow-hidden rounded-2xl">
      <div className="flex flex-col gap-3 border-b border-white/[0.06] p-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="section-label">Execution timeline</p>
          <h3 className="mt-1 text-sm font-semibold text-white">CPU / GPU Gantt</h3>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-3 text-[10px] text-slate-500">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-sm bg-cyan-400/80" /> kernel
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-sm bg-violet-400/80" /> memcpy
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-sm bg-sky-400/70" /> cpu_op
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-sm bg-amber-400/80" /> runtime
            </span>
          </div>
          <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-black/20 p-0.5">
            <button
              type="button"
              onClick={() => setZoom((value) => Math.max(1, value - 1))}
              className="rounded-md p-1.5 text-slate-400 hover:bg-white/[0.06] hover:text-white"
              aria-label="Zoom out"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <span className="w-9 text-center text-[10px] text-slate-400">{zoom}x</span>
            <button
              type="button"
              onClick={() => setZoom((value) => Math.min(8, value + 1))}
              className="rounded-md p-1.5 text-slate-400 hover:bg-white/[0.06] hover:text-white"
              aria-label="Zoom in"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto p-4">
        <div style={{ width: `${zoom * 100}%`, minWidth: zoom > 1 ? 720 : undefined }}>
          <div className="mb-2 flex items-center justify-between pl-14 text-[10px] text-slate-600">
            {ticks.map((tick) => (
              <span key={tick}>{formatMs(span * tick, 1)}</span>
            ))}
          </div>

          <div className="relative">
            {steps.map((step) => (
              <div
                key={`${step.ts}-${step.name}`}
                className="pointer-events-none absolute inset-y-0 z-0 border-l border-dashed border-white/[0.08]"
                style={{ left: `${((step.ts - min) / span) * 100}%` }}
              />
            ))}

            {[
              { label: "GPU", icon: Zap, rows: gpu, accent: "text-cyan-300" },
              { label: "CPU", icon: Cpu, rows: cpu, accent: "text-sky-300" },
            ].map((row) => {
              const RowIcon = row.icon;
              return (
                <div key={row.label} className="mb-2 flex items-stretch gap-2">
                  <div className="flex w-12 shrink-0 items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    <RowIcon className={`h-3.5 w-3.5 ${row.accent}`} />
                    {row.label}
                  </div>
                  <div className="relative h-14 flex-1 overflow-hidden rounded-lg border border-white/[0.05] bg-black/25">
                    <div className="absolute inset-0 bg-[linear-gradient(90deg,rgba(148,163,184,0.06)_1px,transparent_1px)] bg-[length:25%_100%]" />
                    {row.rows.map((event, index) => {
                      const left = ((event.ts - min) / span) * 100;
                      const width = Math.max((event.dur / span) * 100, 0.15);
                      return (
                        <motion.button
                          key={`${event.ts}-${event.name}-${index}`}
                          type="button"
                          initial={{ scaleX: 0, opacity: 0 }}
                          whileInView={{ scaleX: 1, opacity: 1 }}
                          viewport={{ once: true }}
                          transition={{
                            duration: 0.35,
                            delay: Math.min(index * 0.004, 0.5),
                            ease: [0.16, 1, 0.3, 1],
                          }}
                          onMouseEnter={() => setHovered(event)}
                          onMouseLeave={() => setHovered(null)}
                          onFocus={() => setHovered(event)}
                          onBlur={() => setHovered(null)}
                          title={`${event.name} · ${formatMs(event.dur, 3)}`}
                          className={`absolute top-1/2 h-7 -translate-y-1/2 origin-left rounded-sm ${colorFor(event.cat)} transition-all duration-150 hover:z-10 hover:brightness-125 hover:ring-1 hover:ring-white/40`}
                          style={{ left: `${left}%`, width: `${width}%` }}
                          aria-label={`${event.name}, ${formatMs(event.dur, 3)}`}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="flex min-h-[42px] items-center gap-2 border-t border-white/[0.06] bg-black/20 px-4 py-2 text-[11px]">
        {hovered ? (
          <>
            <span className={`h-2 w-2 rounded-sm ${colorFor(hovered.cat)}`} />
            <span className="max-w-[55%] truncate font-mono text-slate-300">{hovered.name}</span>
            <span className="text-slate-600">·</span>
            <span className="text-slate-500">{hovered.cat}</span>
            <span className="text-slate-600">·</span>
            <span className="text-slate-400">{formatMs(hovered.dur, 3)}</span>
            {hovered.stream !== null && hovered.stream !== undefined && (
              <span className="text-slate-600">· stream {hovered.stream}</span>
            )}
          </>
        ) : (
          <span className="text-slate-600">
            Hover a bar to inspect · {sampled.length} sampled events · {steps.length} steps
          </span>
        )}
      </div>
    </div>
  );
}