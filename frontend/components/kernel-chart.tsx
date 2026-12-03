"use client";

import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { motion } from "framer-motion";
import { formatMs } from "@/lib/format";
import type { KernelDelta } from "@/lib/types";

function shortName(name: string): string {
  const cleaned = name
    .replace(/^void\s+/, "")
    .replace(/<.*$/, "")
    .replace(/::/g, "::")
    .trim();
  return cleaned.length > 34 ? `${cleaned.slice(0, 32)}…` : cleaned;
}

export default function KernelChart({
  regressions,
  improvements,
}: {
  regressions: KernelDelta[];
  improvements: KernelDelta[];
}) {
  const data = [...regressions, ...improvements]
    .sort((a, b) => Math.abs(b.delta_ms) - Math.abs(a.delta_ms))
    .slice(0, 8)
    .map((item) => ({
      name: shortName(item.name),
      fullName: item.name,
      delta: Number(item.delta_ms.toFixed(3)),
      status: item.status,
    }));

  if (!data.length) {
    return (
      <div className="glass flex h-[280px] items-center justify-center rounded-2xl text-sm text-slate-500">
        No kernel deltas to chart.
      </div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true }}
      transition={{ duration: 0.5 }}
      className="glass rounded-2xl p-4"
    >
      <div className="mb-2 flex items-center justify-between">
        <div>
          <p className="section-label">Kernel deltas</p>
          <h3 className="mt-1 text-sm font-semibold text-white">Top movers by absolute time</h3>
        </div>
        <div className="flex items-center gap-3 text-[10px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-sm bg-rose-400" /> regression
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-sm bg-emerald-400" /> improvement
          </span>
        </div>
      </div>
      <div style={{ height: Math.max(240, data.length * 38) }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 16, bottom: 4, left: 8 }}
            barCategoryGap={6}
          >
            <XAxis
              type="number"
              tick={{ fill: "#64748b", fontSize: 10 }}
              axisLine={false}
              tickLine={false}
              tickFormatter={(value: number) => `${value > 0 ? "+" : ""}${value}`}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={168}
              tick={{ fill: "#94a3b8", fontSize: 9, fontFamily: "var(--font-mono)" }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ fill: "rgba(148,163,184,0.06)" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const item = payload[0].payload;
                return (
                  <div className="max-w-xs rounded-xl border border-white/10 bg-ink-900/95 p-3 shadow-card backdrop-blur-xl">
                    <p className="break-all font-mono text-[10px] leading-relaxed text-slate-300">
                      {item.fullName}
                    </p>
                    <p
                      className={`mt-1 text-sm font-semibold ${
                        item.delta > 0 ? "text-rose-300" : "text-emerald-300"
                      }`}
                    >
                      {item.delta > 0 ? "+" : ""}
                      {formatMs(item.delta, 3)}
                    </p>
                  </div>
                );
              }}
            />
            <Bar dataKey="delta" radius={[0, 6, 6, 0]} isAnimationActive animationDuration={900}>
              {data.map((item) => (
                <Cell
                  key={item.fullName}
                  fill={item.delta > 0 ? "rgba(251,113,133,0.85)" : "rgba(52,211,153,0.85)"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </motion.div>
  );
}