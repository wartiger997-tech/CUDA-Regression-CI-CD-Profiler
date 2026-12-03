from __future__ import annotations

from pathlib import Path

from gpu_profiler.advisor import build_advisor_report
from gpu_profiler.aggregate import aggregate_from_paths, aggregate_metrics
from gpu_profiler.analyzer import analyze_trace


def test_aggregate_median(base_trace: Path, candidate_trace: Path) -> None:
    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    aggregate = aggregate_metrics([base, cand, base])
    assert aggregate.trace_name == "aggregate (3 runs)"
    assert aggregate.step_stats.count == base.step_stats.count
    assert aggregate.kernel_count >= 1
    assert aggregate.timeline
    report = build_advisor_report(aggregate)
    assert report.findings is not None


def test_aggregate_from_paths(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    metrics = aggregate_from_paths([base_trace, candidate_trace, base_trace])
    assert metrics.trace_name == "aggregate (3 runs)"
    assert metrics.event_count > 0
    assert metrics.trace_sha256 is None
    assert any("Aggregated" in warning for warning in metrics.warnings)


def test_aggregate_single_run(base_trace: Path) -> None:
    metrics, _ = analyze_trace(base_trace)
    assert aggregate_metrics([metrics]) is metrics