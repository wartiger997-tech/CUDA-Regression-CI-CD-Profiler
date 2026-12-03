"""Typed, deterministic errors used across the profiler."""

from __future__ import annotations


class ProfilerError(Exception):
    """Base class for all expected profiler failures."""


class TraceParseError(ProfilerError):
    """Raised when a trace cannot be parsed or is structurally invalid."""

    def __init__(self, message: str, *, path: str | None = None, line: int | None = None):
        self.path = path
        self.line = line
        prefix = f"{path}: " if path else ""
        if line is not None:
            prefix = f"{prefix}line {line}: "
        super().__init__(prefix + message)


class TraceTooLargeError(ProfilerError):
    """Raised when an uploaded or local trace exceeds the configured limit."""

    def __init__(self, message: str, *, size_bytes: int | None = None, limit_bytes: int | None = None):
        self.size_bytes = size_bytes
        self.limit_bytes = limit_bytes
        super().__init__(message)


class CollectorUnavailableError(ProfilerError):
    """Raised when NVML / pynvml cannot be initialised."""


class ConfigurationError(ProfilerError):
    """Raised for invalid runtime configuration."""