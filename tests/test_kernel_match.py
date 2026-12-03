from __future__ import annotations

from gpu_profiler.diff import _fuzzy_candidate_map, build_kernel_deltas
from gpu_profiler.models import KernelStat
from gpu_profiler.trace_parser import normalize_kernel_name


def _kernel(name: str, total: float) -> KernelStat:
    return KernelStat(
        name=name,
        key=normalize_kernel_name(name),
        count=1,
        total_ms=total,
        mean_ms=total,
        min_ms=total,
        max_ms=total,
        pct_gpu_time=0.0,
    )


def test_normalize_kernel_name() -> None:
    assert normalize_kernel_name("void at::native::foo<0x1234>") == "at::native::foo<0xADDR>"
    assert normalize_kernel_name("  void   foo  __launch_bounds__(128) ") == "foo"
    assert normalize_kernel_name("") == "unknown"


def test_normalized_matching_unifies_template_addresses(base_trace, candidate_trace) -> None:
    from gpu_profiler.analyzer import analyze_trace

    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    base = base.model_copy(
        update={"kernels": [_kernel("void at::native::foo<0x1111>", 10.0)]}
    )
    cand = cand.model_copy(
        update={"kernels": [_kernel("at::native::foo<0x2222>", 12.0)]}
    )
    normalized = build_kernel_deltas(base, cand, match="normalized")
    assert len(normalized) == 1
    assert normalized[0].delta_ms == 2.0
    exact = build_kernel_deltas(base, cand, match="exact")
    assert len(exact) == 2
    assert {item.status for item in exact} == {"new", "removed"}


def test_fuzzy_matching(base_trace, candidate_trace) -> None:
    from gpu_profiler.analyzer import analyze_trace

    base, _ = analyze_trace(base_trace)
    cand, _ = analyze_trace(candidate_trace)
    base = base.model_copy(
        update={"kernels": [_kernel("at::native::gemm_kernel<64, 64, 32>", 10.0)]}
    )
    cand = cand.model_copy(
        update={"kernels": [_kernel("at::native::gemm_kernel<64, 64, 32> (clone)", 11.0)]}
    )
    deltas = build_kernel_deltas(base, cand, match="fuzzy")
    assert len(deltas) == 1
    assert deltas[0].status == "regression"


def test_fuzzy_candidate_map_is_deterministic() -> None:
    first = _fuzzy_candidate_map(["alpha_kernel"], ["alpha_kernel_clone"])
    second = _fuzzy_candidate_map(["alpha_kernel"], ["alpha_kernel_clone"])
    assert first == second == {"alpha_kernel_clone": "alpha_kernel"}