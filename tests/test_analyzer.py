from __future__ import annotations

from pathlib import Path

from gpu_profiler.advisor import AdvisorConfig, build_advisor_report
from gpu_profiler.analyzer import (
    analyze_raw,
    analyze_trace,
    union_length,
)
from gpu_profiler.trace_parser import parse_trace
from tests.conftest import write_trace


def _event(name: str, cat: str, ts: float, dur: float, **kwargs):
    event = {"name": name, "cat": cat, "ph": "X", "ts": ts, "dur": dur, "pid": 1, "tid": 1}
    event.update(kwargs)
    return event


def test_analyze_synthetic(base_trace: Path) -> None:
    metrics, advisor = analyze_trace(base_trace)
    assert metrics.event_count > 0
    assert metrics.step_stats.count == 6
    assert metrics.step_stats.source == "profiler_step"
    assert 11.0 < metrics.step_stats.mean_ms < 13.0
    assert 0 <= metrics.gpu_active_pct <= 100
    assert 0 <= metrics.cpu_idle_bubble_pct <= 100
    assert metrics.peak_vram_gb is not None and metrics.peak_vram_gb > 1.0
    assert metrics.kernels
    assert metrics.kernels[0].total_ms >= metrics.kernels[-1].total_ms
    assert metrics.dataloader_count > 0
    assert any(f.id == "dataloader_stall" for f in advisor.findings)
    assert advisor.critical_count + advisor.warning_count + advisor.info_count == len(
        advisor.findings
    )


def test_analyze_raw_matches_file(base_trace: Path) -> None:
    raw = parse_trace(base_trace, prefer_ijson=False)
    metrics, _ = analyze_raw(raw)
    file_metrics, _ = analyze_trace(base_trace)
    assert metrics.step_stats.mean_ms == file_metrics.step_stats.mean_ms
    assert metrics.event_count == file_metrics.event_count


def test_no_steps_falls_back_to_span(tmp_path: Path) -> None:
    events = [
        _event("k", "kernel", 0, 1000, args={"stream": 7}),
        _event("op", "cpu_op", 0, 400),
    ]
    path = write_trace(tmp_path / "nosteps.json", events)
    metrics, advisor = analyze_trace(path)
    assert metrics.step_stats.source == "trace_span"
    assert metrics.step_stats.count == 1
    assert metrics.step_stats.mean_ms == 1.0
    assert any(f.id == "missing_profiler_steps" for f in advisor.findings)


def test_no_gpu_events(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "cpu.json", [_event("op", "cpu_op", 0, 1000)])
    metrics, _ = analyze_trace(path)
    assert metrics.gpu_busy_ms == 0
    assert metrics.gpu_active_pct == 0
    assert metrics.peak_vram_gb is None
    assert any("GPU" in warning for warning in metrics.warnings)


def test_memory_fragmentation_rule(tmp_path: Path) -> None:
    events = [
        _event("ProfilerStep#1", "user_annotation", 0, 10_000),
        _event(
            "[memory]",
            "gpu_user_annotation",
            9_000,
            0.001,
            args={"Total Allocated": 1_000, "Total Reserved": 2_000},
        ),
    ]
    path = write_trace(tmp_path / "frag.json", events)
    metrics, advisor = analyze_trace(path)
    assert metrics.fragmentation_pct == 50.0
    assert any(f.id == "vram_fragmentation" for f in advisor.findings)


def test_advisor_config_thresholds(tmp_path: Path) -> None:
    events = [
        _event("ProfilerStep#1", "user_annotation", 0, 10_000),
        _event(
            "enumerate(DataLoader)#x",
            "user_annotation",
            0,
            1_000,
        ),
    ]
    path = write_trace(tmp_path / "dl.json", events)
    metrics, _ = analyze_trace(path)
    strict = build_advisor_report(metrics, AdvisorConfig(dataloader_pct=1.0))
    assert any(f.id == "dataloader_stall" for f in strict.findings)
    loose = build_advisor_report(metrics, AdvisorConfig(dataloader_pct=50.0))
    assert not any(f.id == "dataloader_stall" for f in loose.findings)


def test_throughput_and_efficiency(base_trace: Path) -> None:
    metrics, _ = analyze_trace(base_trace)
    assert metrics.throughput_steps_per_s > 0
    assert metrics.gpu_efficiency_pct >= 0
    assert metrics.memcpy_bandwidth_gbps >= 0


def test_union_length_sorts_and_merges() -> None:
    assert union_length([(10, 20), (0, 5), (5, 15)]) == 20