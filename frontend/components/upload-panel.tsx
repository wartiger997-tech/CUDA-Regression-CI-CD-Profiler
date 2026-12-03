"use client";

import {
  ArrowRightLeft,
  FileJson,
  Loader2,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import { useRef, useState } from "react";
import { formatBytes } from "@/lib/format";
import type { GateThresholds } from "@/lib/api";

interface UploadPanelProps {
  baseline: File | null;
  candidate: File | null;
  onBaseline: (file: File | null) => void;
  onCandidate: (file: File | null) => void;
  thresholds: GateThresholds;
  onThresholds: (thresholds: GateThresholds) => void;
  onCompare: () => void;
  onDemo: () => void;
  busy: boolean;
}

function DropSlot({
  label,
  accent,
  file,
  onFile,
}: {
  label: string;
  accent: "cyan" | "violet";
  file: File | null;
  onFile: (file: File | null) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const accentRing =
    accent === "cyan"
      ? "hover:border-cyan-300/40 hover:bg-cyan-400/[0.04]"
      : "hover:border-violet-300/40 hover:bg-violet-400/[0.04]";
  const accentText = accent === "cyan" ? "text-cyan-300" : "text-violet-300";

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        const dropped = event.dataTransfer.files?.[0];
        if (dropped) onFile(dropped);
      }}
      className={`group relative flex min-h-[168px] flex-col items-center justify-center rounded-2xl border border-dashed p-5 text-center transition-all duration-300 ${
        dragging
          ? "border-cyan-300/70 bg-cyan-400/[0.07]"
          : `border-white/12 bg-white/[0.025] ${accentRing}`
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".json,.gz,application/json,application/gzip"
        className="hidden"
        onChange={(event) => {
          const selected = event.target.files?.[0];
          if (selected) onFile(selected);
          event.target.value = "";
        }}
      />
      <AnimatePresence mode="wait">
        {file ? (
          <motion.div
            key="file"
            initial={{ opacity: 0, y: 8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.97 }}
            className="flex w-full flex-col items-center gap-2"
          >
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-white/[0.06] ring-1 ring-inset ring-white/10">
              <FileJson className={`h-5 w-5 ${accentText}`} />
            </span>
            <span className="max-w-full truncate text-sm font-medium text-white">{file.name}</span>
            <span className="text-xs text-slate-500">{formatBytes(file.size)}</span>
            <button
              type="button"
              onClick={() => onFile(null)}
              className="mt-1 inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-slate-500 transition-colors hover:bg-white/[0.06] hover:text-rose-300"
            >
              <X className="h-3 w-3" /> remove
            </button>
          </motion.div>
        ) : (
          <motion.button
            key="empty"
            type="button"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => inputRef.current?.click()}
            className="flex flex-col items-center gap-2"
          >
            <motion.span
              animate={{ y: [0, -4, 0] }}
              transition={{ duration: 3, repeat: Infinity, ease: "easeInOut" }}
              className="flex h-11 w-11 items-center justify-center rounded-xl bg-white/[0.05] ring-1 ring-inset ring-white/10"
            >
              <UploadCloud className={`h-5 w-5 ${accentText}`} />
            </motion.span>
            <span className="text-sm font-medium text-slate-300">{label}</span>
            <span className="text-xs text-slate-500">drop a .json / .json.gz trace or click</span>
          </motion.button>
        )}
      </AnimatePresence>
    </div>
  );
}

export default function UploadPanel({
  baseline,
  candidate,
  onBaseline,
  onCandidate,
  thresholds,
  onThresholds,
  onCompare,
  onDemo,
  busy,
}: UploadPanelProps) {
  const [showThresholds, setShowThresholds] = useState(false);
  const ready = Boolean(baseline && candidate) && !busy;

  return (
    <motion.section
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
      className="glass relative overflow-hidden rounded-3xl p-5 sm:p-6"
    >
      <div className="pointer-events-none absolute -right-24 -top-24 h-64 w-64 rounded-full bg-cyan-500/10 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-24 -left-24 h-64 w-64 rounded-full bg-violet-500/10 blur-3xl" />

      <div className="relative flex flex-col gap-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="section-label">Compare runs</p>
            <h2 className="mt-1 text-lg font-semibold text-white">Baseline vs candidate</h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowThresholds((value) => !value)}
              className="btn-ghost !px-3 !py-2 text-xs"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Thresholds
            </button>
            <button type="button" onClick={onDemo} className="btn-ghost !px-3 !py-2 text-xs">
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              Demo
            </button>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-[1fr_auto_1fr] sm:items-center">
          <DropSlot label="Baseline trace" accent="cyan" file={baseline} onFile={onBaseline} />
          <div className="hidden justify-center sm:flex">
            <span className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-white/[0.04]">
              <ArrowRightLeft className="h-4 w-4 text-slate-400" />
            </span>
          </div>
          <DropSlot
            label="Candidate trace"
            accent="violet"
            file={candidate}
            onFile={onCandidate}
          />
        </div>

        <AnimatePresence>
          {showThresholds && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              className="overflow-hidden"
            >
              <div className="grid gap-3 rounded-2xl border border-white/[0.07] bg-black/20 p-4 sm:grid-cols-3">
                {(
                  [
                    ["maxLatencyIncreasePct", "Max latency increase", "%"],
                    ["maxVramIncreasePct", "Max VRAM increase", "%"],
                    ["maxKernelRegressionPct", "Max kernel regression", "%"],
                  ] as const
                ).map(([key, label, unit]) => (
                  <label key={key} className="block">
                    <span className="mb-1.5 block text-[11px] uppercase tracking-wider text-slate-500">
                      {label}
                    </span>
                    <span className="relative block">
                      <input
                        type="number"
                        min={0}
                        step={0.5}
                        value={thresholds[key]}
                        onChange={(event) =>
                          onThresholds({
                            ...thresholds,
                            [key]: Math.max(0, Number(event.target.value) || 0),
                          })
                        }
                        className="w-full rounded-xl border border-white/10 bg-ink-900/80 px-3 py-2 pr-9 text-sm text-white outline-none transition-colors focus:border-cyan-300/50"
                      />
                      <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-500">
                        {unit}
                      </span>
                    </span>
                  </label>
                ))}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="flex flex-col-reverse items-stretch gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs text-slate-500">
            Traces are streamed and parsed server-side. Files are deleted after analysis.
          </p>
          <motion.button
            type="button"
            onClick={onCompare}
            disabled={!ready}
            whileHover={ready ? { scale: 1.015 } : undefined}
            whileTap={ready ? { scale: 0.985 } : undefined}
            className="btn-primary min-w-[190px]"
          >
            {busy ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing traces…
              </>
            ) : (
              <>
                <ArrowRightLeft className="h-4 w-4" />
                Compare runs
              </>
            )}
          </motion.button>
        </div>
      </div>
    </motion.section>
  );
}