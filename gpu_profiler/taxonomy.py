"""Small, deterministic kernel taxonomy used for grouping and reporting."""

from __future__ import annotations

import re

_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("memcpy", re.compile(r"memcpy|copy", re.IGNORECASE)),
    ("memset", re.compile(r"memset|fill", re.IGNORECASE)),
    ("gemm", re.compile(r"gemm|matmul|cublas|sgemm|hgemm|wgrad|dgrad", re.IGNORECASE)),
    ("convolution", re.compile(r"conv|cudnn|implicit", re.IGNORECASE)),
    ("normalisation", re.compile(r"batch_norm|layer_norm|norm|softmax", re.IGNORECASE)),
    ("reduction", re.compile(r"reduce|sum|mean|var|cdf|scan", re.IGNORECASE)),
    ("elementwise", re.compile(r"elementwise|vectorized|unary|binary|activation|relu|gelu", re.IGNORECASE)),
    ("indexing", re.compile(r"index|gather|scatter|embedding|sort", re.IGNORECASE)),
)


def kernel_family(name: str) -> str:
    """Return a coarse family label for a CUDA kernel name."""

    for family, pattern in _FAMILY_PATTERNS:
        if pattern.search(name):
            return family
    return "other"