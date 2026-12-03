"use client";

import { ArrowDownUp, Search } from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import { useMemo, useState } from "react";
import DeltaBadge from "./ui/delta-badge";
import { formatMs } from "@/lib/format";
import type { KernelDelta } from "@/lib/types";

type Filter = "all" | "regression" | "improvement" | "new";
type Sort = "delta_desc" | "delta_asc" | "name";

export default function KernelTable({
  regressions,
  improvements,
  newKernels,
  removedKernels,
}: {
  regressions: KernelDelta[];
  improvements: KernelDelta[];
  newKernels: KernelDelta[];
  removedKernels: KernelDelta[];
}) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<Sort>("delta_desc");
  const [limit, setLimit] = useState(25);

  const all = useMemo(
    () => [...regressions, ...improvements, ...newKernels, ...removedKernels],
    [regressions, improvements, newKernels, removedKernels],
  );

  const rows = useMemo(() => {
    const filtered = all.filter((item) => {
      const matchesQuery = item.name.toLowerCase().includes(query.toLowerCase());
      const matchesFilter =
        filter === "all" ||
        item.status === filter ||
        (filter === "regression" && item.status === "new");
      return matchesQuery && matchesFilter;
    });
    return filtered.sort((a, b) => {
      if (sort === "name") return a.name.localeCompare(b.name);
      if (sort === "delta_asc") return a.delta_ms - b.delta_ms;
      return b.delta_ms - a.delta_ms;
    });
  }, [all, query, filter, sort]);

  const visible = rows.slice(0, limit);

  return (
    <div className="glass overflow-hidden rounded-2xl">
      <div className="flex flex-col gap-3 border-b border-white/[0.06] p-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <p className="section-label">Hotspot kernels</p>
          <h3 className="mt-1 text-sm font-semibold text-white">
            Kernel diff table{" "}
            <span className="ml-1 text-xs font-normal text-slate-500">
              {regressions.length + newKernels.length} regression(s)
            </span>
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                setLimit(25);
              }}
              placeholder="Search kernels…"
              className="w-52 rounded-lg border border-white/10 bg-black/25 py-2 pl-8 pr-3 text-xs text-white placeholder:text-slate-600 outline-none transition-colors focus:border-cyan-300/40"
            />
          </label>
          <select
            value={filter}
            onChange={(event) => {
              setFilter(event.target.value as Filter);
              setLimit(25);
            }}
            className="rounded-lg border border-white/10 bg-black/25 px-2.5 py-2 text-xs text-slate-300 outline-none focus:border-cyan-300/40"
          >
            <option value="all">All kernels</option>
            <option value="regression">Regressions</option>
            <option value="improvement">Improvements</option>
            <option value="new">New kernels</option>
          </select>
          <button
            type="button"
            onClick={() =>
              setSort((value) =>
                value === "delta_desc" ? "delta_asc" : value === "delta_asc" ? "name" : "delta_desc",
              )
            }
            className="btn-ghost !px-2.5 !py-2 text-xs"
            title="Change sort order"
          >
            <ArrowDownUp className="h-3.5 w-3.5" />
            {sort === "delta_desc" ? "Δ desc" : sort === "delta_asc" ? "Δ asc" : "A-Z"}
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[720px] border-collapse text-left">
          <thead>
            <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-[0.14em] text-slate-600">
              <th className="px-4 py-2.5 font-medium">Kernel</th>
              <th className="px-3 py-2.5 font-medium">Family</th>
              <th className="px-3 py-2.5 text-right font-medium">Baseline</th>
              <th className="px-3 py-2.5 text-right font-medium">Candidate</th>
              <th className="px-3 py-2.5 text-right font-medium">Δ time</th>
              <th className="px-3 py-2.5 text-right font-medium">Δ %</th>
              <th className="px-4 py-2.5 text-right font-medium">Status</th>
            </tr>
          </thead>
          <tbody>
            <AnimatePresence initial={false}>
              {visible.map((item) => (
                <motion.tr
                  key={item.name}
                  layout
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.18 }}
                  className="group border-b border-white/[0.04] transition-colors last:border-0 hover:bg-white/[0.025]"
                >
                  <td className="max-w-[380px] px-4 py-2.5">
                    <span
                      className="block truncate font-mono text-[11px] text-slate-300 group-hover:text-white"
                      title={item.name}
                    >
                      {item.name}
                    </span>
                    <span className="text-[10px] text-slate-600">
                      {item.baseline_count} → {item.candidate_count} launches
                    </span>
                  </td>
                  <td className="px-3 py-2.5">
                    <span className="rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-slate-400">
                      {item.family ?? "other"}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[11px] text-slate-500">
                    {formatMs(item.baseline_ms, 3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[11px] text-slate-300">
                    {formatMs(item.candidate_ms, 3)}
                  </td>
                  <td
                    className={`px-3 py-2.5 text-right font-mono text-[11px] ${
                      item.delta_ms > 0
                        ? "text-rose-300"
                        : item.delta_ms < 0
                          ? "text-emerald-300"
                          : "text-slate-500"
                    }`}
                  >
                    {item.delta_ms > 0 ? "+" : ""}
                    {formatMs(item.delta_ms, 3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-[11px] text-slate-400">
                    {item.pct_change === null || item.pct_change === undefined
                      ? "new"
                      : `${item.pct_change > 0 ? "+" : ""}${item.pct_change.toFixed(1)}%`}
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <DeltaBadge status={item.status} compact />
                  </td>
                </motion.tr>
              ))}
            </AnimatePresence>
            {!visible.length && (
              <tr>
                <td colSpan={7} className="px-4 py-10 text-center text-sm text-slate-500">
                  No kernels match the current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {rows.length > limit && (
        <div className="border-t border-white/[0.06] p-3 text-center">
          <button
            type="button"
            onClick={() => setLimit((value) => value + 25)}
            className="btn-ghost !py-2 text-xs"
          >
            Show {Math.min(25, rows.length - limit)} more of {rows.length}
          </button>
        </div>
      )}
    </div>
  );
}