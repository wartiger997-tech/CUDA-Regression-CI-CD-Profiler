#!/usr/bin/env python3
"""Standalone live-GPU collector.

Usage:
    python scripts/collect_gpu.py --output live.jsonl --duration 60 --interval 1

Requires ``pynvml`` (``pip install gpu-ci-profiler[gpu]``) and an NVIDIA driver.
"""

from __future__ import annotations

import argparse
import sys

from gpu_profiler.collector import collect_to_file
from gpu_profiler.errors import ProfilerError


def main() -> int:
    parser = argparse.ArgumentParser(description="Log live NVIDIA GPU metrics.")
    parser.add_argument("--output", required=True, help="output .jsonl or .json path")
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument("--device", type=int, default=None, help="GPU index (default: all)")
    parser.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    args = parser.parse_args()
    try:
        written = collect_to_file(
            args.output,
            duration=args.duration,
            interval=args.interval,
            device_index=args.device,
            output_format=args.format,
        )
    except ProfilerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    print(f"Wrote {written} sample(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())