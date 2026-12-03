"""PyTorch/CUDA Performance & CI Regression Profiler.

Public entry points:
    gpu_profiler.trace_parser  -- streaming Chrome Trace / torch.profiler ingestion
    gpu_profiler.analyzer      -- deterministic metric extraction
    gpu_profiler.advisor       -- bottleneck detection
    gpu_profiler.diff          -- baseline vs candidate comparison
    gpu_profiler.gate          -- CI pass/fail gate
    gpu_profiler.collector     -- live NVML hardware sampling
    gpu_profiler.api           -- FastAPI service
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]