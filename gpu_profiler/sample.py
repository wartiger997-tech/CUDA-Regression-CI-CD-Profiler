"""Trace generators.

``generate_torch_trace`` produces a **real** ``torch.profiler`` Chrome trace
from a small model (requires PyTorch; CUDA is used when available).

``generate_synthetic_trace`` produces a deterministic, dependency-free Chrome
trace used by the test-suite, the demo dashboard and CI smoke jobs.  It follows
the same schema as ``export_chrome_trace`` (``ProfilerStep`` annotations,
``kernel``/``gpu_memcpy`` events, memory snapshots, CUDA runtime calls).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

KERNELS = [
    "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>>",
    "void at::native::batch_norm_collect_statistics_kernel",
    "void gemm::Kernel<gemm::GemmConfig<64, 64, 32, 4, 4, 4, 2>>",
    "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>",
    "void cudnn::detail::implicit_convolve_sgemm",
]


def generate_torch_trace(
    output: str | Path,
    *,
    steps: int = 12,
    device: str = "auto",
    batch_size: int = 64,
    hidden: int = 512,
    num_workers: int = 0,
) -> Path:
    """Generate a real ``torch.profiler`` trace from a small PyTorch model."""

    try:
        import torch
        from torch import nn
        from torch.profiler import ProfilerActivity, profile, schedule
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:  # pragma: no cover - depends on optional torch
        raise RuntimeError(
            "PyTorch is required to generate a real trace: pip install torch"
        ) from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if steps < 1:
        raise ValueError("steps must be >= 1")

    torch.manual_seed(1729)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model = nn.Sequential(
        nn.Linear(hidden, hidden),
        nn.ReLU(inplace=True),
        nn.Linear(hidden, hidden),
        nn.ReLU(inplace=True),
        nn.Linear(hidden, 10),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    dataset = TensorDataset(
        torch.randn(batch_size * steps, hidden), torch.randint(0, 10, (batch_size * steps,))
    )
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    activities = [ProfilerActivity.CPU]
    if device.startswith("cuda"):
        activities.append(ProfilerActivity.CUDA)

    trace_path = destination
    with profile(
        activities=activities,
        schedule=schedule(wait=1, warmup=1, active=steps),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for index, (features, labels) in enumerate(loader):
            if index >= steps + 2:
                break
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(features)
            loss = outputs.gather(1, labels.unsqueeze(1)).mean()
            loss.backward()
            optimizer.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            prof.step()

    prof.export_chrome_trace(str(trace_path))
    return trace_path


def _event(
    name: str,
    cat: str,
    ts: float,
    dur: float,
    *,
    pid: int = 1,
    tid: int = 1,
    args: dict[str, Any] | None = None,
    ph: str = "X",
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "name": name,
        "cat": cat,
        "ph": ph,
        "ts": ts,
        "pid": pid,
        "tid": tid,
    }
    if dur is not None:
        event["dur"] = dur
    if args:
        event["args"] = args
    return event


def generate_synthetic_trace(
    output: str | Path,
    *,
    steps: int = 8,
    regression: float = 1.0,
    seed: int = 7,
    step_ms: float = 12.0,
) -> Path:
    """Generate a deterministic synthetic Chrome trace (no PyTorch needed)."""

    if steps < 1:
        raise ValueError("steps must be >= 1")
    if regression <= 0:
        raise ValueError("regression must be > 0")
    rng = random.Random(seed)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = []
    t = 1000.0
    allocated = 2_000_000_000
    reserved = 2_400_000_000

    for step in range(1, steps + 1):
        jitter = 1.0 + rng.uniform(-0.03, 0.03)
        duration = step_ms * 1000.0 * jitter
        start = t
        events.append(
            _event(
                f"ProfilerStep#{step}",
                "user_annotation",
                start,
                duration,
                tid=1,
                args={"Profiler Step": step},
            )
        )
        # DataLoader marker (CPU-side input stall).
        events.append(
            _event(
                "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__",
                "user_annotation",
                start,
                900.0 * jitter,
                tid=1,
            )
        )
        # CPU ops.
        events.append(
            _event("aten::linear", "cpu_op", start + 1000, 500.0, tid=1,
                   args={"External id": 100 + step, "Input Dims": [[64, 512], [512, 512]]})
        )
        events.append(
            _event("aten::relu_", "cpu_op", start + 1600, 120.0, tid=1,
                   args={"External id": 101 + step})
        )
        # Host-to-device copy.
        events.append(
            _event(
                "Memcpy HtoD (Pinned -> Device)",
                "gpu_memcpy",
                start + 800,
                180.0 * regression,
                tid=7,
                args={"bytes": 64 * 512 * 4, "stream": 7, "device": 0},
            )
        )
        # CUDA runtime launch + sync.
        events.append(
            _event("cudaLaunchKernel", "cuda_runtime", start + 1800, 30.0, tid=1,
                   args={"correlation": 200 + step})
        )
        events.append(
            _event("cudaStreamSynchronize", "cuda_runtime", start + duration - 250, 90.0, tid=1)
        )
        # Kernels on a compute stream.
        kernel_start = start + 1900
        for k_index, kernel_name in enumerate(KERNELS):
            base = [2600.0, 900.0, 1800.0, 700.0, 1200.0][k_index]
            kernel_dur = base * regression * (1.0 + rng.uniform(-0.02, 0.02))
            events.append(
                _event(
                    kernel_name,
                    "kernel",
                    kernel_start,
                    kernel_dur,
                    tid=7,
                    args={
                        "stream": 7,
                        "device": 0,
                        "correlation": 300 + step * 10 + k_index,
                        "grid": [64, 1, 1],
                        "block": [128, 1, 1],
                    },
                )
            )
            kernel_start += kernel_dur + 20.0
        if regression > 1.0:
            events.append(
                _event(
                    "void candidate::quantized_matmul_kernel<float, 4, 4>",
                    "kernel",
                    kernel_start,
                    1500.0 * (regression - 1.0),
                    tid=7,
                    args={"stream": 7, "device": 0, "grid": [32, 1, 1], "block": [64, 1, 1]},
                )
            )
        # Memory snapshot.
        allocated = int(2_000_000_000 + step * 12_000_000 * regression)
        reserved = int(allocated + 300_000_000 + step * 8_000_000)
        events.append(
            _event(
                "[memory]",
                "gpu_user_annotation",
                start + duration - 10,
                0.001,
                tid=7,
                args={
                    "Device Type": 1,
                    "Device Id": 0,
                    "Bytes": 12_000_000,
                    "Total Allocated": allocated,
                    "Total Reserved": reserved,
                },
            )
        )
        t = start + duration

    trace = {
        "schemaVersion": 1,
        "traceName": f"synthetic-regression-{regression:.2f}",
        "deviceProperties": [
            {
                "id": 0,
                "name": "NVIDIA A100-SXM4-80GB",
                "totalGlobalMem": 85_899_345_920,
                "computeMajor": 8,
                "computeMinor": 0,
            }
        ],
        "traceEvents": events,
    }
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(trace, handle, separators=(",", ":"))
    return destination