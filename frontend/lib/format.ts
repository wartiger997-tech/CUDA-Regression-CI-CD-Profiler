import type { DeltaStatus, Severity } from "./types";

export function formatNumber(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return value.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatMs(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined) return "n/a";
  if (Math.abs(value) >= 1000) return `${formatNumber(value / 1000, 2)} s`;
  return `${formatNumber(value, decimals)} ms`;
}

export function formatPct(value: number | null | undefined, decimals = 1): string {
  if (value === null || value === undefined) return "n/a";
  return `${formatNumber(value, decimals)}%`;
}

export function formatGb(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined) return "n/a";
  return `${formatNumber(value, decimals)} GB`;
}

export function formatSigned(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined) return "n/a";
  const sign = value > 0 ? "+" : "";
  return `${sign}${formatNumber(value, decimals)}`;
}

export function formatDelta(
  value: number | null | undefined,
  unit: string,
  decimals = 2,
): string {
  if (value === null || value === undefined) return "n/a";
  const sign = value > 0 ? "+" : "";
  return `${sign}${formatNumber(value, decimals)}${unit ? ` ${unit}` : ""}`;
}

export function statusLabel(status: DeltaStatus): string {
  switch (status) {
    case "regression":
      return "Regression";
    case "improvement":
      return "Improved";
    case "new":
      return "New";
    case "removed":
      return "Removed";
    case "unknown":
      return "Unknown";
    default:
      return "Unchanged";
  }
}

export function statusClasses(status: DeltaStatus): string {
  switch (status) {
    case "regression":
      return "border-rose-400/30 bg-rose-400/10 text-rose-300";
    case "improvement":
      return "border-emerald-400/30 bg-emerald-400/10 text-emerald-300";
    case "new":
      return "border-amber-400/30 bg-amber-400/10 text-amber-300";
    case "removed":
      return "border-sky-400/30 bg-sky-400/10 text-sky-300";
    case "unknown":
      return "border-slate-400/20 bg-slate-400/10 text-slate-400";
    default:
      return "border-slate-400/20 bg-slate-400/10 text-slate-300";
  }
}

export function severityClasses(severity: Severity): string {
  switch (severity) {
    case "critical":
      return "border-rose-400/30 bg-rose-400/10 text-rose-300";
    case "warning":
      return "border-amber-400/30 bg-amber-400/10 text-amber-300";
    default:
      return "border-sky-400/30 bg-sky-400/10 text-sky-300";
  }
}

export function severityGlow(severity: Severity): string {
  switch (severity) {
    case "critical":
      return "shadow-[0_0_30px_-12px_rgba(251,113,133,0.65)]";
    case "warning":
      return "shadow-[0_0_30px_-12px_rgba(251,191,36,0.55)]";
    default:
      return "shadow-[0_0_30px_-12px rgba(56,189,248,0.45)]";
  }
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "n/a";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${formatNumber(value, value >= 100 ? 0 : 1)} ${units[index]}`;
}

export function timeAgo(iso: string | null | undefined): string {
  if (!iso) return "just now";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "just now";
  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (seconds < 5) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.round(hours / 24)}d ago`;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}