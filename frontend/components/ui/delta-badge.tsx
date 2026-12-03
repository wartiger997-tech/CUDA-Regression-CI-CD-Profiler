"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { motion } from "framer-motion";
import { statusClasses, statusLabel } from "@/lib/format";
import type { DeltaStatus } from "@/lib/types";

export default function DeltaBadge({
  status,
  children,
  compact = false,
}: {
  status: DeltaStatus;
  children?: React.ReactNode;
  compact?: boolean;
}) {
  const Icon =
    status === "regression" || status === "new"
      ? ArrowUpRight
      : status === "improvement" || status === "removed"
        ? ArrowDownRight
        : Minus;
  return (
    <motion.span
      initial={{ opacity: 0, scale: 0.9 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.25 }}
      className={`chip ${statusClasses(status)} ${compact ? "px-2 py-0.5 text-[10px]" : ""}`}
    >
      <Icon className="h-3 w-3" />
      {children ?? statusLabel(status)}
    </motion.span>
  );
}