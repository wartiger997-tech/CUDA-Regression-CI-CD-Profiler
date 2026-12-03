#!/usr/bin/env python3
"""Benchmark the streaming parser and analyzer on large synthetic traces.

Usage:
    python benchmarks/benchmark.py --sizes 10,25,50 --iterations 3 --json

The generator streams events directly to disk (no multi-hundred-MB Python list),
then the parser is exercised end-to-end.  Results include wall time, peak Python
allocations (tracemalloc) and process RSS.
"""

from __future__ import annotations

import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

from gpu_profiler.analyzer import analyze_raw
from gpu_profiler.trace_parser import parse_trace

KERNELS = [
    "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>>",
    "void gemm::Kernel<gemm::GemmConfig<64, 64, 32, 4, 4, 4, 2>>",
    "void at::native::batch_norm_collect_statistics_kernel",
    "void cudnn::detail::implicit_convolve_sgemm",
    "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>",
]


def generate_large_trace(path: Path, target_mb: int) -> tuple[int, int]:
    """Stream a valid Chrome trace to *path*; returns (events, bytes)."""

    target_bytes = target_mb * 1024 * 1024
    path.parent.mkdir(parents=True, exist_ok=True)
    events = 0
    ts = 1000.0
    step = 0
    with path.open("w", encoding="utf-8") as handle:
        handle.write('{"schemaVersion":1,"traceName":"benchmark","traceEvents":[')
        first = True
        while path.stat().st_size < target_bytes:
            step += 1
            duration = 12_000.0
            start = ts
            batch = [
                {
                    "name": f"ProfilerStep#{step}",
                    "cat": "user_annotation",
                    "ph": "X",
                    "ts": start,
                    "dur": duration,
                    "pid": 1,
                    "tid": 1,
                },
                {
                    "name": "enumerate(DataLoader)#x",
                    "cat": "user_annotation",
                    "ph": "X",
                    "ts": start,
                    "dur": 900.0,
                    "pid": 1,
                    "tid": 1,
                },
                {
                    "name": "aten::linear",
                    "cat": "cpu_op",
                    "ph": "X",
                    "ts": start + 1000,
                    "dur": 500.0,
                    "pid": 1,
                    "tid": 1,
                    "args": {"External id": step},
                },
                {
                    "name": "Memcpy HtoD (Pinned -> Device)",
                    "cat": "gpu_memcpy",
                    "ph": "X",
                    "ts": start + 800,
                    "dur": 180.0,
                    "pid": 1,
                    "tid": 7,
                    "args": {"bytes": 262144, "stream": 7, "device": 0},
                },
                {
                    "name": "cudaStreamSynchronize",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "ts": start + duration - 250,
                    "dur": 90.0,
                    "pid": 1,
                    "tid": 1,
                },
            ]
            kernel_start = start + 1900
            for index, name in enumerate(KERNELS):
                dur = [2600.0, 900.0, 1800.0, 700.0, 1200.0][index]
                batch.append(
                    {
                        "name": name,
                        "cat": "kernel",
                        "ph": "X",
                        "ts": kernel_start,
                        "dur": dur,
                        "pid": 1,
                        "tid": 7,
                        "args": {"stream": 7, "device": 0, "grid": [64, 1, 1], "block": [128, 1, 1]},
                    }
                )
                kernel_start += dur + 20
            batch.append(
                {
                    "name": "[memory]",
                    "cat": "gpu_user_annotation",
                    "ph": "X",
                    "ts": start + duration - 10,
                    "dur": 0.001,
                    "pid": 1,
                    "tid": 7,
                    "args": {
                        "Device Type": 1,
                        "Device Id": 0,
                        "Bytes": 12_000_000,
                        "Total Allocated": 2_000_000_000 + step * 12_000_000,
                        "Total Reserved": 2_400_000_000 + step * 12_000_000,
                    },
                }
            )
            for event in batch:
                if not first:
                    handle.write(",")
                first = False
                handle.write(json.dumps(event, separators=(",", ":")))
                events += 1
            ts = start + duration
        handle.write("]}")
    return events, path.stat().st_size


def measure(path: Path) -> dict[str, float | int]:
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    data = parse_trace(path, prefer_ijson=True, max_timeline_events=4000)
    parse_seconds = time.perf_counter() - started
    _metrics, _advisor = analyze_raw(data)
    analyze_seconds = time.perf_counter() - started - parse_seconds
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "parse_seconds": round(parse_seconds, 4),
        "analyze_seconds": round(analyze_seconds, 4),
        "total_seconds": round(parse_seconds + analyze_seconds, 4),
        "rss_delta_mb": round(max(0, rss_after - rss_before) / 1024, 2),
        "events": data.event_count,
        "kernels": len(data.kernel_totals),
        "timeline": len(data.timeline),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="10,25")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="gpu-prof-bench-") as tmp:
        tmp_path = Path(tmp)
        for size in sizes:
            trace = tmp_path / f"trace-{size}mb.json"
            events, nbytes = generate_large_trace(trace, size)
            for iteration in range(1, args.iterations + 1):
                row = measure(trace)
                row.update({"size_mb": size, "iteration": iteration, "file_mb": round(nbytes / 1024 / 1024, 1), "events": events})
                results.append(row)
                if not args.json:
                    print(
                        f"{size:>3} MB  iter {iteration}  "
                        f"parse {row['parse_seconds']:.3f}s  "
                        f"analyze {row['analyze_seconds']:.3f}s  "
                        f"rss {row['rss_delta_mb']:.1f} MB  "
                        f"events {row['events']:,}"
                    )
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())