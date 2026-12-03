"use client";

import { motion, useReducedMotion } from "framer-motion";

export default function Background() {
  const reduced = useReducedMotion();
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="absolute inset-0 bg-ink-950" />
      <div className="grid-overlay absolute inset-0 opacity-70" />
      <div className="absolute inset-x-0 top-0 h-[520px] bg-[radial-gradient(ellipse_60%_60%_at_50%_0%,rgba(34,211,238,0.16),transparent_70%)]" />
      <div className="absolute inset-x-0 top-0 h-[520px] bg-[radial-gradient(ellipse_40%_50%_at_80%_10%,rgba(167,139,250,0.14),transparent_70%)]" />
      <motion.div
        className="absolute left-[8%] top-[18%] h-72 w-72 rounded-full bg-cyan-500/10 blur-[100px]"
        animate={reduced ? undefined : { x: [0, 40, 0], y: [0, 24, 0] }}
        transition={{ duration: 18, repeat: Infinity, ease: "easeInOut" }}
      />
      <motion.div
        className="absolute right-[6%] top-[38%] h-80 w-80 rounded-full bg-violet-500/10 blur-[110px]"
        animate={reduced ? undefined : { x: [0, -50, 0], y: [0, 30, 0] }}
        transition={{ duration: 22, repeat: Infinity, ease: "easeInOut" }}
      />
      <motion.div
        className="absolute bottom-[8%] left-[35%] h-72 w-72 rounded-full bg-emerald-500/[0.07] blur-[110px]"
        animate={reduced ? undefined : { x: [0, 30, 0], y: [0, -20, 0] }}
        transition={{ duration: 26, repeat: Infinity, ease: "easeInOut" }}
      />
      <div className="noise absolute inset-0 opacity-[0.035] mix-blend-soft-light" />
      <div className="absolute inset-x-0 bottom-0 h-64 bg-gradient-to-t from-ink-950 to-transparent" />
    </div>
  );
}