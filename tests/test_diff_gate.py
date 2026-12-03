from __future__ import annotations

import json
from pathlib import Path

from gpu_profiler.analyzer import analyze_trace
from gpu_profiler.diff import build_diff, build_kernel_deltas, diff_from_paths
from gpu_profiler.gate import GateConfig, build_gate


def test_diff_regression_and_gate(candidate_trace: Path, base_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    assert diff.gate is not None
    assert diff.gate.passed is False
    assert diff.gate.exit_code == 1
    assert "vram" in diff.gate.failures or "kernel" in diff.gate.failures
    assert diff.kernel_regression_count > 0
    assert diff.kernel_regressions
    assert diff.kernel_regressions[0].delta_ms > 0
    by_key = {metric.key: metric for metric in diff.metrics}
    assert by_key["peak_vram_gb"].status == "regression"
    assert by_key["total_kernel_ms"].status == "regression"
    assert by_key["gpu_active_pct"].status == "improvement"


def test_diff_improved_passes(improved_trace: Path, base_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(improved_trace))
    assert diff.gate is not None
    assert diff.gate.passed is True
    assert diff.gate.exit_code == 0
    by_key = {metric.key: metric for metric in diff.metrics}
    assert by_key["total_kernel_ms"].status == "improvement"
    assert by_key["peak_vram_gb"].status == "improvement"


def test_diff_is_deterministic(base_trace: Path, candidate_trace: Path) -> None:
    first = diff_from_paths(str(base_trace), str(candidate_trace))
    second = diff_from_paths(str(base_trace), str(candidate_trace))
    first_payload = first.model_dump(exclude={"generated_at"})
    second_payload = second.model_dump(exclude={"generated_at"})
    first_payload["gate"]["generated_at"] = None
    second_payload["gate"]["generated_at"] = None
    assert first_payload == second_payload


def test_top_k_limits_kernel_lists(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(
        str(base_trace),
        str(candidate_trace),
        config=GateConfig(top_k=2),
    )
    assert len(diff.kernel_regressions) <= 2
    assert len(diff.kernel_improvements) <= 2
    assert diff.kernel_regression_count > 2


def test_gate_unknown_vram_is_not_a_failure(base_trace: Path, candidate_trace: Path) -> None:
    base_metrics, base_advisor = analyze_trace(base_trace)
    cand_metrics, cand_advisor = analyze_trace(candidate_trace)
    base_metrics = base_metrics.model_copy(update={"peak_vram_gb": None})
    diff = build_diff(base_metrics, cand_metrics, base_advisor, cand_advisor)
    assert diff.gate is not None
    vram_check = next(check for check in diff.gate.checks if check.name == "vram")
    assert vram_check.status == "unknown"
    assert "vram" not in diff.gate.failures


def test_gate_fail_on_subset(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(
        str(base_trace),
        str(candidate_trace),
        config=GateConfig(fail_on=frozenset({"latency"})),
    )
    assert diff.gate is not None
    assert [check.name for check in diff.gate.checks] == ["latency"]
    assert diff.gate.passed is True


def test_kernel_deltas_new_and_removed(base_trace: Path, candidate_trace: Path) -> None:
    base_metrics, _ = analyze_trace(base_trace)
    cand_metrics, _ = analyze_trace(candidate_trace)
    deltas = build_kernel_deltas(base_metrics, cand_metrics)
    assert any(item.status == "new" for item in deltas)
    assert all(item.status != "removed" for item in deltas)


def test_build_gate_zero_baseline(base_trace: Path, candidate_trace: Path) -> None:
    base_metrics, _ = analyze_trace(base_trace)
    cand_metrics, _ = analyze_trace(candidate_trace)
    base_metrics = base_metrics.model_copy(
        update={"step_stats": base_metrics.step_stats.model_copy(update={"mean_ms": 0.0})}
    )
    gate = build_gate(base_metrics, cand_metrics, [])
    latency = next(check for check in gate.checks if check.name == "latency")
    assert latency.status == "unknown"


def test_diff_json_roundtrip(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    payload = json.loads(diff.model_dump_json())
    assert payload["gate"]["passed"] is False
    assert payload["metrics"]
    assert payload["kernel_regressions"]