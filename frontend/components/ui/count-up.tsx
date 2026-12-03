"use client";

import { animate, useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";

interface CountUpProps {
  value: number | null | undefined;
  decimals?: number;
  duration?: number;
  className?: string;
  suffix?: string;
  prefix?: string;
}

export default function CountUp({
  value,
  decimals = 2,
  duration = 1.1,
  className,
  suffix = "",
  prefix = "",
}: CountUpProps) {
  const reduced = useReducedMotion();
  const [display, setDisplay] = useState(0);
  const previous = useRef(0);

  useEffect(() => {
    if (value === null || value === undefined || Number.isNaN(value)) return;
    if (reduced) {
      setDisplay(value);
      previous.current = value;
      return;
    }
    const from = previous.current;
    const controls = animate(from, value, {
      duration,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (latest) => setDisplay(latest),
    });
    previous.current = value;
    return () => controls.stop();
  }, [value, duration, reduced]);

  if (value === null || value === undefined || Number.isNaN(value)) {
    return <span className={className}>n/a</span>;
  }

  return (
    <span className={className}>
      {prefix}
      {display.toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })}
      {suffix}
    </span>
  );
}