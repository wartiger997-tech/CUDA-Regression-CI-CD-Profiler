"use client";

import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Info,
  Lightbulb,
  Sparkles,
} from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import { severityClasses, severityGlow } from "@/lib/format";
import type { AdvisorFinding, AdvisorReport, Severity } from "@/lib/types";

const ICONS: Record<Severity, typeof Info> = {
  critical: AlertOctagon,
  warning: AlertTriangle,
  info: Info,
};

function FindingCard({ finding, index }: { finding: AdvisorFinding; index: number }) {
  const Icon = ICONS[finding.severity] ?? Info;
  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, height: 0 }}
      transition={{ duration: 0.3, delay: index * 0.04 }}
      className={`relative overflow-hidden rounded-xl border bg-white/[0.025] p-4 ${severityClasses(
        finding.severity,
      )} ${severityGlow(finding.severity)}`}
    >
      <div className="flex items-start gap-3">
        <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-black/25 ring-1 ring-inset ring-white/10">
          <Icon className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h4 className="text-sm font-semibold text-white">{finding.title}</h4>
            <span className="rounded-md bg-black/25 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-slate-400">
              {finding.id}
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">{finding.detail}</p>
          <div className="mt-2 flex items-start gap-2 rounded-lg border border-white/[0.06] bg-black/20 p-2.5">
            <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300/80" />
            <p className="text-[11px] leading-relaxed text-slate-400">{finding.recommendation}</p>
          </div>
          {(finding.observed !== null && finding.observed !== undefined) ||
          (finding.threshold !== null && finding.threshold !== undefined) ? (
            <div className="mt-2 flex items-center gap-3 font-mono text-[10px] text-slate-500">
              <span>observed {finding.observed ?? "n/a"}</span>
              <span className="h-1 w-1 rounded-full bg-slate-700" />
              <span>threshold {finding.threshold ?? "n/a"}</span>
            </div>
          ) : null}
        </div>
      </div>
    </motion.article>
  );
}

export default function AdvisorPanel({
  advisor,
  newFindings,
  resolvedFindings,
}: {
  advisor: AdvisorReport;
  newFindings: AdvisorFinding[];
  resolvedFindings: AdvisorFinding[];
}) {
  const hasNew = newFindings.length > 0;
  return (
    <div className="space-y-4">
      <div className="glass rounded-2xl p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="section-label">Bottleneck advisor</p>
            <h3 className="mt-1 text-sm font-semibold text-white">
              Deterministic findings
              <span className="ml-2 inline-flex items-center gap-1 rounded-full border border-cyan-300/20 bg-cyan-300/[0.07] px-2 py-0.5 text-[10px] font-normal text-cyan-300">
                <Sparkles className="h-3 w-3" /> candidate
              </span>
            </h3>
          </div>
          <div className="flex items-center gap-2 text-[11px]">
            <span className="chip border-rose-400/30 bg-rose-400/10 text-rose-300">
              {advisor.critical_count} critical
            </span>
            <span className="chip border-amber-400/30 bg-amber-400/10 text-amber-300">
              {advisor.warning_count} warning
            </span>
            <span className="chip border-sky-400/30 bg-sky-400/10 text-sky-300">
              {advisor.info_count} info
            </span>
          </div>
        </div>

        {hasNew && (
          <div className="mt-3 rounded-xl border border-amber-300/20 bg-amber-300/[0.05] p-3">
            <p className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
              <AlertTriangle className="h-3.5 w-3.5" /> New since baseline ({newFindings.length})
            </p>
            <div className="space-y-2">
              <AnimatePresence>
                {newFindings.map((finding, index) => (
                  <FindingCard key={`new-${finding.id}`} finding={finding} index={index} />
                ))}
              </AnimatePresence>
            </div>
          </div>
        )}

        <div className="mt-3 space-y-2">
          <AnimatePresence>
            {advisor.findings.map((finding, index) => (
              <FindingCard key={finding.id} finding={finding} index={index + newFindings.length} />
            ))}
          </AnimatePresence>
          {!advisor.findings.length && (
            <div className="flex flex-col items-center gap-2 rounded-xl border border-emerald-400/15 bg-emerald-400/[0.04] px-4 py-8 text-center">
              <CheckCircle2 className="h-6 w-6 text-emerald-300" />
              <p className="text-sm font-medium text-emerald-200">No bottlenecks detected</p>
              <p className="text-xs text-slate-500">
                All deterministic advisor rules are within thresholds.
              </p>
            </div>
          )}
        </div>

        {resolvedFindings.length > 0 && (
          <div className="mt-3 rounded-xl border border-emerald-400/15 bg-emerald-400/[0.04] p-3">
            <p className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" /> Resolved since baseline (
              {resolvedFindings.length})
            </p>
            <div className="flex flex-wrap gap-1.5">
              {resolvedFindings.map((finding) => (
                <span
                  key={finding.id}
                  className="rounded-md border border-emerald-400/20 bg-emerald-400/[0.06] px-2 py-1 font-mono text-[10px] text-emerald-300/80"
                >
                  {finding.id}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}