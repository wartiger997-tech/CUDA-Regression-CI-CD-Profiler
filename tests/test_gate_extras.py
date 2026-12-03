from __future__ import annotations

from pathlib import Path

from gpu_profiler.analyzer import analyze_trace
from gpu_profiler.diff import build_diff
from gpu_profiler.gate import GateConfig, build_gate
from gpu_profiler.trace_parser import parse_trace


def test_trace_sha256_and_size(base_trace: Path) -> None:
    raw = parse_trace(base_trace)
    assert raw.trace_sha256 is not None
    assert len(raw.trace_sha256) == 64
    assert raw.file_size_bytes == base_trace.stat().st_size

    metrics, _ = analyze_trace(base_trace)
    assert metrics.trace_sha256 == raw.trace_sha256
    assert metrics.file_size_bytes == base_trace.stat().st_size


def test_percentile_latency_gate(base_trace: Path, candidate_trace: Path) -> None:
    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    cand = cand.model_copy(
        update={
            "step_stats": cand.step_stats.model_copy(
                update={"p99_ms": cand.step_stats.p99_ms * 2}
            )
        }
    )
    gate = build_gate(
        base,
        cand,
        [],
        GateConfig(
            max_p99_latency_increase_pct=5.0,
            fail_on=frozenset({"latency"}),
        ),
    )
    p99 = next(check for check in gate.checks if check.name == "latency_p99")
    assert p99.status == "failed"
    assert gate.passed is False
    assert "latency_p99" in gate.failures


def test_kernel_count_gate(base_trace: Path, candidate_trace: Path) -> None:
    base, base_advisor = analyze_trace(base_trace)
    cand, cand_advisor = analyze_trace(candidate_trace)
    diff = build_diff(
        base,
        cand,
        base_advisor,
        cand_advisor,
        config=GateConfig(
            max_kernel_regressions=1,
            fail_on=frozenset({"kernel"}),
        ),
    )
    assert diff.gate is not None
    count_check = next(
        check for check in diff.gate.checks if check.name == "kernel_count"
    )
    assert count_check.status == "failed"
    assert diff.gate.passed is False


def test_absolute_step_time_gate(base_trace: Path, candidate_trace: Path) -> None:
    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    gate = build_gate(
        base,
        cand,
        [],
        GateConfig(
            max_step_time_ms=1.0,
            fail_on=frozenset({"latency"}),
        ),
    )
    absolute = next(
        check for check in gate.checks if check.name == "latency_absolute"
    )
    assert absolute.status == "failed"
    assert gate.passed is False


def test_severity_gate(base_trace: Path, candidate_trace: Path) -> None:
    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    gate = build_gate(
        base,
        cand,
        [],
        GateConfig(
            max_severity_score=0.1,
            fail_on=frozenset({"severity"}),
        ),
    )
    assert gate.passed is False
    assert "severity" in gate.failures


def test_gate_config_rejects_negative_percentile() -> None:
    try:
        GateConfig(max_p99_latency_increase_pct=-1)
    except ValueError as exc:
        assert "p99" in str(exc)
    else:
        raise AssertionError("expected ValueError")