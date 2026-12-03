"use client";

import { CheckCircle2, Copy, MinusCircle, ShieldAlert, ShieldCheck, XCircle } from "lucide-react";
import { motion } from "framer-motion";
import { useState } from "react";
import StatusPill from "./ui/status-pill";
import type { GateResult, SeverityReport } from "@/lib/types";

export default function GateBanner({
  gate,
  summary,
  severity,
}: {
  gate: GateResult | null;
  summary: string;
  severity?: SeverityReport | null;
}) {
  const [copied, setCopied] = useState(false);
  if (!gate) return null;
  const passed = gate.passed;
  const Icon = passed ? ShieldCheck : ShieldAlert;

  const copyVerdict = async () => {
    const text = `${passed ? "PASS" : "FAIL"} — ${summary} (exit ${gate.exit_code})`;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <motion.section
      initial={{ opacity: 0, y: 18, scale: 0.99 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
      className={`relative overflow-hidden rounded-2xl border p-5 ${
        passed
          ? "border-emerald-400/25 bg-gradient-to-r from-emerald-500/[0.12] via-emerald-500/[0.05] to-transparent"
          : "border-rose-400/25 bg-gradient-to-r from-rose-500/[0.14] via-rose-500/[0.06] to-transparent"
      }`}
    >
      <motion.div
        aria-hidden
        className={`absolute inset-y-0 -left-1/3 w-1/3 skew-x-12 bg-gradient-to-r from-transparent via-white/[0.06] to-transparent ${
          passed ? "" : "via-rose-200/[0.08]"
        }`}
        animate={{ x: ["0%", "500%"] }}
        transition={{ duration: 3.2, repeat: Infinity, repeatDelay: 1.4, ease: "easeInOut" }}
      />
      <div className="relative flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <span
            className={`mt-0.5 flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ring-1 ring-inset ${
              passed
                ? "bg-emerald-400/10 text-emerald-300 ring-emerald-400/25"
                : "bg-rose-400/10 text-rose-300 ring-rose-400/25"
            }`}
          >
            <Icon className="h-6 w-6" />
          </span>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-semibold text-white">
                {passed ? "CI gate passed" : "Regression detected"}
              </h2>
              <span
                className={`chip ${
                  passed
                    ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-300"
                    : "border-rose-400/30 bg-rose-400/10 text-rose-300"
                }`}
              >
                exit {gate.exit_code}
              </span>
              {severity && (
                <span className="chip border-violet-400/30 bg-violet-400/10 text-violet-300">
                  severity {severity.score.toFixed(1)}/100 · {severity.label}
                </span>
              )}
            </div>
            <p className="mt-1 max-w-3xl text-sm text-slate-400">{summary}</p>
          </div>
        </div>
        <div className="flex flex-wrap gap-2 sm:justify-end">
          {gate.checks.map((check) => {
            const CheckIcon =
              check.status === "passed"
                ? CheckCircle2
                : check.status === "failed"
                  ? XCircle
                  : MinusCircle;
            return (
              <span
                key={check.name}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.07] bg-black/20 px-2.5 py-1.5 text-[11px] text-slate-400"
                title={check.detail}
              >
                <CheckIcon
                  className={`h-3.5 w-3.5 ${
                    check.status === "passed"
                      ? "text-emerald-400"
                      : check.status === "failed"
                        ? "text-rose-400"
                        : "text-slate-500"
                  }`}
                />
                {check.name}
              </span>
            );
          })}
          <StatusPill status={passed ? "passed" : "failed"}>
            {passed ? "mergeable" : "blocked"}
          </StatusPill>
          <button
            type="button"
            onClick={copyVerdict}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-black/20 px-2.5 py-1.5 text-[11px] text-slate-400 transition-colors hover:border-cyan-300/30 hover:text-white"
            title="Copy CI verdict"
          >
            {copied ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "copied" : "copy"}
          </button>
        </div>
      </div>
    </motion.section>
  );
}