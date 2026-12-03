import type { CheckStatus } from "@/lib/types";

const classes: Record<CheckStatus, string> = {
  passed: "border-emerald-400/30 bg-emerald-400/10 text-emerald-300",
  failed: "border-rose-400/30 bg-rose-400/10 text-rose-300",
  skipped: "border-slate-400/20 bg-slate-400/10 text-slate-400",
  unknown: "border-amber-400/30 bg-amber-400/10 text-amber-300",
};

export default function StatusPill({
  status,
  children,
}: {
  status: CheckStatus;
  children?: React.ReactNode;
}) {
  return (
    <span className={`chip ${classes[status]}`}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {children ?? status}
    </span>
  );
}