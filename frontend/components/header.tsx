"use client";

import { Activity, Github, Menu, X } from "lucide-react";
import { motion } from "framer-motion";
import { useState } from "react";

export type HealthState = "checking" | "online" | "offline";

const links = [
  { href: "#overview", label: "Overview" },
  { href: "#timeline", label: "Timeline" },
  { href: "#kernels", label: "Kernels" },
  { href: "#advisor", label: "Advisor" },
];

export default function Header({ health }: { health: HealthState }) {
  const [open, setOpen] = useState(false);
  const healthLabel =
    health === "online" ? "API online" : health === "checking" ? "Connecting" : "API offline";
  const healthClass =
    health === "online"
      ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-300"
      : health === "checking"
        ? "border-amber-400/30 bg-amber-400/10 text-amber-300"
        : "border-rose-400/30 bg-rose-400/10 text-rose-300";

  return (
    <header className="sticky top-0 z-40 border-b border-white/[0.06] bg-ink-950/70 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <a href="#overview" className="group flex items-center gap-3">
          <motion.span
            initial={{ rotate: -12, scale: 0.8, opacity: 0 }}
            animate={{ rotate: 0, scale: 1, opacity: 1 }}
            transition={{ type: "spring", stiffness: 220, damping: 18 }}
            className="relative flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400/20 to-violet-500/20 ring-1 ring-inset ring-white/10"
          >
            <Activity className="h-5 w-5 text-cyan-300" />
            <span className="absolute inset-0 rounded-xl bg-cyan-400/20 blur-md transition-opacity group-hover:opacity-100 opacity-0" />
          </motion.span>
          <span className="flex flex-col leading-none">
            <span className="text-sm font-semibold tracking-tight text-white">
              CUDA<span className="text-cyan-300"> CI</span> Profiler
            </span>
            <span className="mt-1 text-[10px] uppercase tracking-[0.22em] text-slate-500">
              PyTorch performance regression control
            </span>
          </span>
        </a>

        <nav className="hidden items-center gap-1 md:flex">
          {links.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="rounded-lg px-3 py-2 text-sm text-slate-400 transition-colors hover:bg-white/[0.05] hover:text-white"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-2">
          <span className={`chip hidden sm:inline-flex ${healthClass}`}>
            <span className="relative flex h-2 w-2">
              {health === "online" && (
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
              )}
              <span className="relative inline-flex h-2 w-2 rounded-full bg-current" />
            </span>
            {healthLabel}
          </span>
          <a
            href="https://github.com/your-org/CUDA-Regression-CI-CD-Profiler"
            target="_blank"
            rel="noreferrer"
            className="btn-ghost hidden h-9 w-9 !p-0 sm:inline-flex"
            aria-label="GitHub repository"
          >
            <Github className="h-4 w-4" />
          </a>
          <button
            type="button"
            onClick={() => setOpen((value) => !value)}
            className="btn-ghost h-9 w-9 !p-0 md:hidden"
            aria-label="Toggle navigation"
          >
            {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {open && (
        <motion.nav
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: "auto", opacity: 1 }}
          className="overflow-hidden border-t border-white/[0.06] bg-ink-950/95 md:hidden"
        >
          <div className="space-y-1 px-4 py-3">
            {links.map((link) => (
              <a
                key={link.href}
                href={link.href}
                onClick={() => setOpen(false)}
                className="block rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-white/[0.05] hover:text-white"
              >
                {link.label}
              </a>
            ))}
          </div>
        </motion.nav>
      )}
    </header>
  );
}