"""``gpu-prof`` command line interface.

Exit codes
----------
0  success / gate passed
1  gate regression (only ``gpu-prof check``)
2  usage, I/O, parse or configuration error
130 interrupted
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .advisor import AdvisorConfig, AdvisorReport
from .aggregate import aggregate_from_paths, build_aggregate_report
from .analyzer import analyze_trace
from .collector import collect_to_file
from .config import load_config
from .diff import diff_from_runs
from .errors import ProfilerError
from .gate import GateConfig
from .logging import configure_logging
from .manifest import write_manifest
from .models import DiffResult, TraceMetrics
from .reporting import (
    to_github_annotations,
    write_html,
    write_junit,
    write_markdown,
)
from .sample import generate_synthetic_trace, generate_torch_trace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt(value: float | None, decimals: int = 2, unit: str = "") -> str:
    if value is None:
        return "n/a"
    suffix = f" {unit}" if unit else ""
    return f"{value:.{decimals}f}{suffix}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _print_metrics(metrics: TraceMetrics, advisor: AdvisorReport, top_k: int) -> None:
    print(f"Trace:        {metrics.trace_name}")
    print(f"Events:       {metrics.event_count:,} (parse errors: {metrics.parse_error_count})")
    print(f"Span:         {_fmt(metrics.trace_span_ms, 3, 'ms')}")
    steps = metrics.step_stats
    print(
        f"Steps:        {steps.count} via {steps.source} | "
        f"mean {_fmt(steps.mean_ms, 3, 'ms')} | median {_fmt(steps.median_ms, 3, 'ms')} | "
        f"p90 {_fmt(steps.p90_ms, 3, 'ms')} | p99 {_fmt(steps.p99_ms, 3, 'ms')}"
    )
    print(
        f"GPU active:   {_fmt(metrics.gpu_active_pct, 2, '%')} "
        f"(busy {_fmt(metrics.gpu_busy_ms, 3, 'ms')})"
    )
    print(
        f"CPU idle:     {_fmt(metrics.cpu_idle_bubble_pct, 2, '%')} "
        f"(busy {_fmt(metrics.cpu_busy_ms, 3, 'ms')})"
    )
    print(
        f"Peak VRAM:    {_fmt(metrics.peak_vram_gb, 3, 'GB')} allocated | "
        f"{_fmt(metrics.peak_reserved_gb, 3, 'GB')} reserved | "
        f"fragmentation {_fmt(metrics.fragmentation_pct, 1, '%')}"
    )
    print(
        f"Kernels:      {metrics.kernel_count} distinct | "
        f"{_fmt(metrics.total_kernel_ms, 3, 'ms')} total | "
        f"HtoD {_fmt(metrics.h2d_ms, 3, 'ms')} | sync {_fmt(metrics.sync_ms, 3, 'ms')}"
    )
    if metrics.dataloader_count:
        print(
            f"DataLoader:   {_fmt(metrics.dataloader_ms, 3, 'ms')} over "
            f"{metrics.dataloader_count} event(s), max {_fmt(metrics.dataloader_max_ms, 3, 'ms')}"
        )
    if metrics.kernels:
        print("Top kernels:")
        for kernel in metrics.kernels[:top_k]:
            print(
                f"  {_fmt(kernel.total_ms, 3, 'ms'):>12}  "
                f"{_fmt(kernel.pct_gpu_time, 1, '%'):>7}  "
                f"n={kernel.count:<6} {kernel.name}"
            )
    if metrics.warnings:
        print("Warnings:")
        for warning in metrics.warnings:
            print(f"  - {warning}")
    if advisor.findings:
        print("Advisor:")
        for finding in advisor.findings:
            print(
                f"  [{finding.severity.upper():<8}] {finding.id}: {finding.title} "
                f"({finding.detail})"
            )
    else:
        print("Advisor:      no findings")


def _print_diff(diff: DiffResult, top_k: int) -> None:
    print(f"Baseline:     {diff.baseline_name or diff.baseline_id or 'n/a'}")
    print(f"Candidate:    {diff.candidate_name or diff.candidate_id or 'n/a'}")
    print("KPI deltas:")
    for metric in diff.metrics:
        delta = (
            f"{metric.delta:+.3f} {metric.unit}".strip()
            if metric.delta is not None
            else "n/a"
        )
        change = _pct(metric.pct_change)
        print(
            f"  {metric.label:<24} {str(metric.baseline):>12} -> "
            f"{str(metric.candidate):>12}  delta {delta:>16}  ({change})  "
            f"[{metric.status}]"
        )
    gate = diff.gate
    if gate:
        print(f"Gate:         {'PASS' if gate.passed else 'FAIL'}")
        for check in gate.checks:
            print(f"  [{check.status.upper():<7}] {check.name}: {check.detail}")
    print(f"Kernel regressions: {diff.kernel_regression_count}")
    for kernel in diff.kernel_regressions[:top_k]:
        change = _pct(kernel.pct_change)
        print(
            f"  {kernel.delta_ms:+10.3f} ms  {change:>9}  "
            f"{kernel.baseline_ms:.3f} -> {kernel.candidate_ms:.3f}  {kernel.name}"
        )
    if diff.new_findings:
        print("New advisor findings:")
        for finding in diff.new_findings:
            print(f"  [{finding.severity.upper()}] {finding.id}: {finding.title}")
    if diff.resolved_findings:
        print("Resolved advisor findings:")
        for finding in diff.resolved_findings:
            print(f"  {finding.id}: {finding.title}")
    print(f"Summary:      {diff.summary}")


def _write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(payload, "model_dump_json"):
        destination.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    else:
        destination.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_reports(diff: DiffResult, args: argparse.Namespace) -> None:
    if getattr(args, "junit", None):
        write_junit(diff, args.junit)
    if getattr(args, "markdown", None):
        write_markdown(diff, args.markdown)
    if getattr(args, "html", None):
        write_html(diff, args.html)
    if getattr(args, "github_annotations", False):
        annotation = to_github_annotations(
            diff, file=getattr(args, "annotation_file", None)
        )
        if annotation:
            sys.stdout.write(annotation)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _provided(flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + "=") for arg in sys.argv[1:])


def _gate_config(args: argparse.Namespace, config_path: str | None) -> GateConfig:
    values = {
        "max_latency_increase_pct": args.max_latency_increase_pct,
        "max_step_time_ms": args.max_step_time_ms,
        "max_p95_latency_increase_pct": args.max_p95_latency_increase_pct,
        "max_p99_latency_increase_pct": args.max_p99_latency_increase_pct,
        "max_vram_increase_pct": args.max_vram_increase_pct,
        "max_kernel_regression_pct": args.max_kernel_regression_pct,
        "max_kernel_regression_ms": args.max_kernel_regression_ms,
        "max_kernel_regressions": args.max_kernel_regressions,
        "max_severity_score": args.max_severity_score,
        "kernel_min_regression_ms": args.kernel_min_regression_ms,
        "max_gpu_active_decrease_pp": args.max_gpu_active_decrease_pp,
        "max_cpu_idle_increase_pp": args.max_cpu_idle_increase_pp,
        "fail_on": args.fail_on,
        "kernel_match": args.kernel_match,
        "top_k": args.top_k,
    }
    file_values = load_config(config_path)
    for key, value in file_values.items():
        if key in values and not _provided("--" + key.replace("_", "-")):
            values[key] = value
    return GateConfig.from_mapping(values)


def _advisor_config(
    args: argparse.Namespace, config_path: str | None
) -> AdvisorConfig | None:
    file_values = load_config(config_path)
    advisor_values = file_values.get("advisor", {})
    if not advisor_values and getattr(args, "advisor_config", None):
        advisor_values = load_config(args.advisor_config)
    return AdvisorConfig.from_mapping(advisor_values) if advisor_values else None


def _cmd_check(args: argparse.Namespace) -> int:
    config = _gate_config(args, args.config)
    advisor_config = _advisor_config(args, args.config)
    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    diff = diff_from_runs(
        args.baseline,
        args.candidate,
        config=config,
        max_file_bytes=max_bytes,
        max_timeline_events=args.max_timeline_events,
        advisor_config=advisor_config,
    )
    if args.report:
        _write_json(args.report, diff)
    _write_reports(diff, args)
    if not args.quiet:
        if args.json:
            print(diff.model_dump_json(indent=2))
        else:
            _print_diff(diff, args.top_k)
    return diff.gate.exit_code if diff.gate else 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    metrics, advisor = analyze_trace(
        args.trace,
        max_file_bytes=max_bytes,
        max_timeline_events=args.max_timeline_events,
        advisor_config=_advisor_config(args, getattr(args, "config", None)),
    )
    if args.report:
        _write_json(
            args.report,
            {
                "metrics": metrics.model_dump(mode="json"),
                "advisor": advisor.model_dump(mode="json"),
            },
        )
    if not args.quiet:
        if args.json:
            print(
                json.dumps(
                    {
                        "metrics": metrics.model_dump(mode="json"),
                        "advisor": advisor.model_dump(mode="json"),
                    },
                    indent=2,
                )
            )
        else:
            _print_metrics(metrics, advisor, args.top_k)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    config = _gate_config(args, args.config)
    advisor_config = _advisor_config(args, args.config)
    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    diff = diff_from_runs(
        args.baseline,
        args.candidate,
        config=config,
        max_file_bytes=max_bytes,
        max_timeline_events=args.max_timeline_events,
        advisor_config=advisor_config,
    )
    if args.report:
        _write_json(args.report, diff)
    _write_reports(diff, args)
    if not args.quiet:
        if args.json:
            print(diff.model_dump_json(indent=2))
        else:
            _print_diff(diff, args.top_k)
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    advisor_config = _advisor_config(args, getattr(args, "config", None))
    metrics = aggregate_from_paths(
        args.traces,
        max_file_bytes=max_bytes,
        max_timeline_events=args.max_timeline_events,
        advisor_config=advisor_config,
    )
    advisor = build_aggregate_report(metrics, advisor_config)
    if args.report:
        _write_json(
            args.report,
            {
                "metrics": metrics.model_dump(mode="json"),
                "advisor": advisor.model_dump(mode="json"),
            },
        )
    if not args.quiet:
        if args.json:
            print(
                json.dumps(
                    {
                        "metrics": metrics.model_dump(mode="json"),
                        "advisor": advisor.model_dump(mode="json"),
                    },
                    indent=2,
                )
            )
        else:
            _print_metrics(metrics, advisor, args.top_k)
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    from .analyzer import analyze_trace

    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb else None
    metrics, _advisor = analyze_trace(
        args.trace,
        max_file_bytes=max_bytes,
        max_timeline_events=args.max_timeline_events,
        compute_hash=True,
    )
    path = write_manifest(
        args.trace,
        args.output,
        metrics=metrics.model_dump(mode="json"),
        label=args.label,
    )
    print(f"Wrote manifest to {path}")
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    written = collect_to_file(
        args.output,
        duration=args.duration,
        interval=args.interval,
        device_index=args.device,
        output_format=args.format,
    )
    print(f"Wrote {written} sample(s) to {args.output}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "gpu_profiler.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    if args.synthetic:
        path = generate_synthetic_trace(
            args.output,
            steps=args.steps,
            regression=args.regression,
            seed=args.seed,
            step_ms=args.step_ms,
        )
    else:
        path = generate_torch_trace(
            args.output,
            steps=args.steps,
            device=args.device,
            batch_size=args.batch_size,
            hidden=args.hidden,
            num_workers=args.workers,
        )
    print(f"Wrote trace to {path}")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_gate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="JSON config file with gate defaults")
    parser.add_argument(
        "--advisor-config", default=None, help="JSON file with advisor thresholds"
    )
    parser.add_argument("--max-latency-increase-pct", type=float, default=5.0)
    parser.add_argument("--max-step-time-ms", type=float, default=None)
    parser.add_argument("--max-p95-latency-increase-pct", type=float, default=None)
    parser.add_argument("--max-p99-latency-increase-pct", type=float, default=None)
    parser.add_argument("--max-vram-increase-pct", type=float, default=5.0)
    parser.add_argument("--max-kernel-regression-pct", type=float, default=10.0)
    parser.add_argument("--max-kernel-regression-ms", type=float, default=5.0)
    parser.add_argument("--max-kernel-regressions", type=int, default=None)
    parser.add_argument("--max-severity-score", type=float, default=None)
    parser.add_argument("--kernel-min-regression-ms", type=float, default=1.0)
    parser.add_argument("--max-gpu-active-decrease-pp", type=float, default=None)
    parser.add_argument("--max-cpu-idle-increase-pp", type=float, default=None)
    parser.add_argument("--fail-on", default="latency,vram,kernel")
    parser.add_argument(
        "--kernel-match", choices=["exact", "normalized", "fuzzy"], default="normalized"
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-file-mb", type=float, default=None)
    parser.add_argument("--max-timeline-events", type=int, default=4000)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--report", default=None, help="write the JSON report to this path")
    parser.add_argument("--junit", default=None, help="write a JUnit XML report")
    parser.add_argument("--markdown", default=None, help="write a Markdown report")
    parser.add_argument("--html", default=None, help="write a self-contained HTML report")
    parser.add_argument(
        "--github-annotations", action="store_true", help="emit GitHub Actions annotations"
    )
    parser.add_argument("--annotation-file", default=None, help="file path for annotations")
    parser.add_argument("--quiet", action="store_true", help="suppress human/JSON stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-prof",
        description="PyTorch/CUDA performance profiler and CI regression gate.",
    )
    parser.add_argument("--version", action="version", version=f"gpu-prof {__version__}")
    parser.add_argument("--log-json", action="store_true", help="emit JSON logs")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="compare baseline vs candidate and exit 1 on regression")
    check.add_argument("--baseline", required=True, action="append")
    check.add_argument("--candidate", required=True, action="append")
    _add_gate_args(check)
    check.set_defaults(func=_cmd_check)

    analyze = sub.add_parser("analyze", help="analyze one trace")
    analyze.add_argument("trace")
    analyze.add_argument("--top-k", type=int, default=10)
    analyze.add_argument("--max-file-mb", type=float, default=None)
    analyze.add_argument("--max-timeline-events", type=int, default=4000)
    analyze.add_argument("--json", action="store_true")
    analyze.add_argument("--report", default=None)
    analyze.add_argument("--config", default=None)
    analyze.add_argument("--advisor-config", default=None)
    analyze.add_argument("--quiet", action="store_true")
    analyze.set_defaults(func=_cmd_analyze)

    diff = sub.add_parser("diff", help="diff two traces without failing the process")
    diff.add_argument("--baseline", required=True, action="append")
    diff.add_argument("--candidate", required=True, action="append")
    _add_gate_args(diff)
    diff.set_defaults(func=_cmd_diff)

    aggregate = sub.add_parser(
        "aggregate", help="median-aggregate repeated runs into one trace summary"
    )
    aggregate.add_argument("--traces", nargs="+", required=True)
    aggregate.add_argument("--top-k", type=int, default=10)
    aggregate.add_argument("--max-file-mb", type=float, default=None)
    aggregate.add_argument("--max-timeline-events", type=int, default=4000)
    aggregate.add_argument("--json", action="store_true")
    aggregate.add_argument("--report", default=None)
    aggregate.add_argument("--config", default=None)
    aggregate.add_argument("--advisor-config", default=None)
    aggregate.add_argument("--quiet", action="store_true")
    aggregate.set_defaults(func=_cmd_aggregate)

    manifest = sub.add_parser("manifest", help="write a trace manifest with SHA-256 provenance")
    manifest.add_argument("--trace", required=True)
    manifest.add_argument("--output", required=True)
    manifest.add_argument("--label", default=None)
    manifest.add_argument("--max-file-mb", type=float, default=None)
    manifest.add_argument("--max-timeline-events", type=int, default=4000)
    manifest.set_defaults(func=_cmd_manifest)

    collect = sub.add_parser("collect", help="sample live NVIDIA GPU metrics")
    collect.add_argument("--output", required=True)
    collect.add_argument("--duration", type=float, default=60.0)
    collect.add_argument("--interval", type=float, default=1.0)
    collect.add_argument("--device", type=int, default=None)
    collect.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    collect.set_defaults(func=_cmd_collect)

    serve = sub.add_parser("serve", help="run the FastAPI dashboard backend")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=_cmd_serve)

    sample = sub.add_parser("sample", help="generate a trace")
    sample.add_argument("--output", required=True)
    sample.add_argument("--steps", type=int, default=12)
    sample.add_argument("--device", default="auto")
    sample.add_argument("--batch-size", type=int, default=64)
    sample.add_argument("--hidden", type=int, default=512)
    sample.add_argument("--workers", type=int, default=0)
    sample.add_argument("--synthetic", action="store_true", help="no PyTorch required")
    sample.add_argument("--regression", type=float, default=1.0)
    sample.add_argument("--seed", type=int, default=7)
    sample.add_argument("--step-ms", type=float, default=12.0)
    sample.set_defaults(func=_cmd_sample)

    version = sub.add_parser("version", help="print the version")
    version.set_defaults(func=lambda _args: print(f"gpu-prof {__version__}") or 0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(json_output=getattr(args, "log_json", False))
    try:
        return int(args.func(args))
    except ProfilerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())