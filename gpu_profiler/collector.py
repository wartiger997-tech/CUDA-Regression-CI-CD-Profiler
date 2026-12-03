"""Live NVIDIA GPU sampling via ``pynvml`` (optional dependency).

The collector never imports ``pynvml`` at module import time, so the API and
CLI remain usable on machines without NVIDIA drivers.  Install the optional
extra with ``pip install gpu-ci-profiler[gpu]``.

Output fields are best-effort: unsupported counters are reported as ``null``
instead of aborting the collection.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import CollectorUnavailableError
from .models import GpuCollectionResponse, GpuSample

logger = logging.getLogger(__name__)


def _load_pynvml():
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CollectorUnavailableError(
            "pynvml is not installed. Install the GPU extra: "
            "pip install 'gpu-ci-profiler[gpu]'"
        ) from exc
    return pynvml


def nvml_available() -> bool:
    """Return True when NVML can be initialised (does not raise)."""

    try:
        pynvml = _load_pynvml()
        pynvml.nvmlInit()
    except Exception:
        return False
    with suppress(Exception):
        pynvml.nvmlShutdown()
    return True


@contextmanager
def _session(device_index: int | None = None):
    pynvml = _load_pynvml()
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        raise CollectorUnavailableError(f"NVML initialisation failed: {exc}") from exc
    try:
        count = int(pynvml.nvmlDeviceGetCount())
        if count <= 0:
            raise CollectorUnavailableError("NVML reported zero NVIDIA devices")
        if device_index is None:
            indices = list(range(count))
        else:
            if device_index < 0 or device_index >= count:
                raise CollectorUnavailableError(
                    f"device index {device_index} out of range (0..{count - 1})"
                )
            indices = [device_index]
        yield pynvml, indices
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            logger.debug("nvmlShutdown failed", exc_info=True)


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _safe(function, *args, default=None):
    try:
        return function(*args)
    except Exception:
        return default


def _sample_device(pynvml, index: int) -> GpuSample:
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    now = datetime.now(timezone.utc)
    name = _decode(_safe(pynvml.nvmlDeviceGetName, handle, default=f"GPU {index}"))

    util = _safe(pynvml.nvmlDeviceGetUtilizationRates, handle)
    mem = _safe(pynvml.nvmlDeviceGetMemoryInfo, handle)
    power_mw = _safe(pynvml.nvmlDeviceGetPowerUsage, handle)
    temp = _safe(
        pynvml.nvmlDeviceGetTemperature, handle, getattr(pynvml, "NVML_TEMPERATURE_GPU", 0)
    )
    clock_sm = _safe(
        pynvml.nvmlDeviceGetClockInfo, handle, getattr(pynvml, "NVML_CLOCK_SM", 0)
    )
    clock_mem = _safe(
        pynvml.nvmlDeviceGetClockInfo, handle, getattr(pynvml, "NVML_CLOCK_MEM", 2)
    )
    pcie_rx = _safe(
        pynvml.nvmlDeviceGetPcieThroughput,
        handle,
        getattr(pynvml, "NVML_PCIE_UTIL_RX_BYTES", 0),
    )
    pcie_tx = _safe(
        pynvml.nvmlDeviceGetPcieThroughput,
        handle,
        getattr(pynvml, "NVML_PCIE_UTIL_TX_BYTES", 1),
    )

    return GpuSample(
        timestamp=now.isoformat(),
        epoch=now.timestamp(),
        index=index,
        name=name,
        utilization_gpu_pct=float(util.gpu) if util is not None else None,
        utilization_memory_pct=float(util.memory) if util is not None else None,
        memory_used_mb=(float(mem.used) / (1024**2)) if mem is not None else None,
        memory_total_mb=(float(mem.total) / (1024**2)) if mem is not None else None,
        power_w=(float(power_mw) / 1000.0) if power_mw is not None else None,
        temperature_c=float(temp) if temp is not None else None,
        clock_sm_mhz=float(clock_sm) if clock_sm is not None else None,
        clock_mem_mhz=float(clock_mem) if clock_mem is not None else None,
        # NVML reports PCIe throughput in KB/s; expose MB/s.
        pcie_rx_mb_s=(float(pcie_rx) / 1024.0) if pcie_rx is not None else None,
        pcie_tx_mb_s=(float(pcie_tx) / 1024.0) if pcie_tx is not None else None,
    )


class GpuSeriesStore:
    """Bounded in-memory ring buffer of recent GPU samples."""

    def __init__(self, maxlen: int = 2000):
        self.maxlen = max(1, maxlen)
        self._samples: deque[GpuSample] = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def append(self, samples: list[GpuSample]) -> None:
        with self._lock:
            self._samples.extend(samples)

    def snapshot(self) -> list[GpuSample]:
        with self._lock:
            return list(self._samples)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)


def collect_into_store(
    store: GpuSeriesStore,
    *,
    duration: float,
    interval: float,
    device_index: int | None = None,
) -> int:
    """Collect samples synchronously into *store*; returns samples written."""

    written = 0
    for batch in iter_samples(
        duration=duration, interval=interval, device_index=device_index
    ):
        store.append(batch)
        written += len(batch)
    return written


def sample_once(device_index: int | None = None) -> GpuCollectionResponse:
    """Take one sample for every selected GPU."""

    try:
        with _session(device_index) as (pynvml, indices):
            samples = [_sample_device(pynvml, index) for index in indices]
        return GpuCollectionResponse(
            available=True, device_count=len(samples), samples=samples
        )
    except CollectorUnavailableError as exc:
        return GpuCollectionResponse(
            available=False, device_count=0, samples=[], error=str(exc)
        )


def iter_samples(
    *,
    duration: float,
    interval: float,
    device_index: int | None = None,
) -> Iterator[list[GpuSample]]:
    """Yield one list of samples per interval for *duration* seconds."""

    if duration < 0:
        raise ValueError("duration must be >= 0")
    if interval <= 0:
        raise ValueError("interval must be > 0")
    deadline = time.monotonic() + duration
    with _session(device_index) as (pynvml, indices):
        while True:
            started = time.monotonic()
            yield [_sample_device(pynvml, index) for index in indices]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(interval, remaining))
            if time.monotonic() - started > interval * 10:
                logger.warning("collector fell behind schedule")


def collect_to_file(
    path: str | Path,
    *,
    duration: float,
    interval: float = 1.0,
    device_index: int | None = None,
    output_format: str = "jsonl",
) -> int:
    """Collect samples to *path*; returns the number of samples written.

    ``jsonl`` is the default because it streams to disk and can be tailed by
    external monitors.  ``json`` produces a single array (bounded by duration).
    """

    if output_format not in {"jsonl", "json"}:
        raise ValueError("output_format must be 'jsonl' or 'json'")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    json_samples: list[GpuSample] = []

    with destination.open("w", encoding="utf-8") as handle:
        if output_format == "json":
            handle.write("[\n")
        try:
            for batch in iter_samples(
                duration=duration, interval=interval, device_index=device_index
            ):
                for sample in batch:
                    if output_format == "jsonl":
                        handle.write(json.dumps(sample.model_dump(mode="json")) + "\n")
                    else:
                        json_samples.append(sample)
                    written += 1
                handle.flush()
        except KeyboardInterrupt:
            logger.info("collection interrupted; flushing partial output")
        finally:
            if output_format == "json":
                for index, sample in enumerate(json_samples):
                    handle.write(json.dumps(sample.model_dump(mode="json")))
                    if index < len(json_samples) - 1:
                        handle.write(",\n")
                handle.write("\n]\n")
    return written