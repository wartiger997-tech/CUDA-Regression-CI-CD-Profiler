"""Streaming ingestion for Chrome Trace / ``torch.profiler`` JSON exports.

The parser is deliberately *streaming*: a 200 MB trace is never loaded into
memory as a single ``json.load`` document.  Events are decoded one object at a
time and folded into bounded accumulators.  ``ijson`` is used when available
(Cython-backed, fastest); a dependency-free incremental ``JSONDecoder`` fallback
is provided so the tool works in minimal CI images.

Supported inputs
----------------
* ``torch.profiler.export_chrome_trace`` output (``{"traceEvents": [...]}``)
* a bare top-level JSON array of trace events
* gzip-compressed variants (``.json.gz``)
* traces containing ``ProfilerStep#N`` annotations, flow events, memory
  snapshots, CUDA runtime calls and multi-stream kernels
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from .errors import TraceParseError, TraceTooLargeError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GPU_CATEGORIES = {
    "kernel",
    "gpu_memcpy",
    "gpu_memset",
    "gpu_memcpy_.gpu",
    "gpu_memset_.gpu",
}

CPU_BUSY_CATEGORIES = {
    "cpu_op",
    "cuda_runtime",
    "python_function",
    "fwdbwd",
    "cpu_instant_event",
}

MEMORY_SNAPSHOT_KEYS_ALLOC = ("total allocated", "total_allocated", "allocated")
MEMORY_SNAPSHOT_KEYS_RESERVED = ("total reserved", "total_reserved", "reserved")

_PROFILER_STEP_RE = re.compile(r"profiler\s*step", re.IGNORECASE)
_DATALOADER_RE = re.compile(
    r"(dataloader|data[ _-]?loader|_data_loader|enumerate\(dataloader)",
    re.IGNORECASE,
)
_SYNC_RE = re.compile(
    r"(cuda(Stream|Device|Event)?Synchronize|cudaMemcpy\(|cudaFree\(|cudaMalloc\()",
    re.IGNORECASE,
)
_LAUNCH_RE = re.compile(r"(launch|memcpy|memset)", re.IGNORECASE)

_BYTES_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kmgt]?i?b)?\s*$", re.IGNORECASE)
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_LAUNCH_BOUNDS_RE = re.compile(r"__launch_bounds__\([^)]*\)")
_BYTE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class NormalizedEvent:
    name: str
    lower_name: str
    cat: str
    is_gpu: bool
    is_cpu_busy: bool
    ph: str
    ts: float
    dur: float
    pid: int | None
    tid: int | None
    args: dict[str, Any]
    event_id: str | None


@dataclass
class RawTraceData:
    """Bounded aggregation result produced by :class:`TraceAccumulator`."""

    event_count: int = 0
    parse_error_count: int = 0
    parse_errors: list[str] = field(default_factory=list)
    min_ts: float | None = None
    max_ts: float | None = None
    kernel_totals: dict[str, list[float]] = field(default_factory=dict)
    kernel_display: dict[str, str] = field(default_factory=dict)
    gpu_intervals: list[tuple[float, float]] = field(default_factory=list)
    cpu_intervals: list[tuple[float, float]] = field(default_factory=list)
    step_intervals: list[tuple[float, float]] = field(default_factory=list)
    memory_samples: list[tuple[float, float, float, int]] = field(default_factory=list)
    memcpy: dict[str, dict[str, float]] = field(default_factory=dict)
    memset: dict[str, dict[str, float]] = field(default_factory=dict)
    sync: dict[str, dict[str, float]] = field(default_factory=dict)
    dataloader: dict[str, dict[str, float]] = field(default_factory=dict)
    runtime_launch_count: int = 0
    timeline: list[dict[str, Any]] = field(default_factory=list)
    timeline_total_events: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    trace_sha256: str | None = None
    file_size_bytes: int | None = None
    peak_allocated_bytes: float = 0.0
    peak_reserved_bytes: float = 0.0


# ---------------------------------------------------------------------------
# Small conversion helpers
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            match = _BYTES_RE.match(text)
            if match:
                number = float(match.group(1))
                unit = (match.group(2) or "b").lower()
                return number * _BYTE_UNITS.get(unit, 1)
    return None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return int(number) if number is not None else None


def _as_bytes(value: Any) -> float | None:
    if isinstance(value, str):
        match = _BYTES_RE.match(value)
        if match:
            number = float(match.group(1))
            unit = (match.group(2) or "b").lower()
            return number * _BYTE_UNITS.get(unit, 1)
    return _as_float(value)


def _clean_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    # Fast path: already single-spaced and trimmed (the common case).
    if (
        "  " not in text
        and "\t" not in text
        and "\n" not in text
        and "\r" not in text
    ):
        return text
    return re.sub(r"\s+", " ", text)


def normalize_kernel_name(value: Any) -> str:
    """Canonicalise a CUDA kernel name for baseline/candidate matching.

    Removes noise that changes between runs/compilers while preserving the
    meaningful template/signature:
      * leading ``void`` return type,
      * hex addresses (template hashes / pointers),
      * ``__launch_bounds__`` annotations,
      * repeated whitespace.
    """

    text = _clean_name(value)
    if (
        not text.startswith("void ")
        and "0x" not in text
        and "__launch_bounds__" not in text
    ):
        return text or "unknown"
    text = re.sub(r"^void\s+", "", text)
    text = _HEX_RE.sub("0xADDR", text)
    text = _LAUNCH_BOUNDS_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "unknown"


def _normalise_cat(value: Any) -> str:
    return str(value or "").strip().lower()


def _is_gpu_event(cat: str, name: str, lower_name: str | None = None) -> bool:
    if cat in GPU_CATEGORIES:
        return True
    if "annotation" in cat:
        return False
    if cat.startswith("gpu_") and "runtime" not in cat:
        return True
    lowered = lower_name if lower_name is not None else name.lower()
    return "kernel" in cat or lowered.startswith("memcpy ") or lowered.startswith("memset ")


def _is_cpu_busy_event(cat: str) -> bool:
    if "annotation" in cat:
        return False
    return cat in CPU_BUSY_CATEGORIES or (cat.startswith("cpu_") and cat != "cpu_instant_event")


def _memory_snapshot(args: dict[str, Any]) -> tuple[float | None, float | None]:
    if not args:
        return None, None
    # Fast path: almost no trace event carries allocator totals.
    if (
        "Total Allocated" not in args
        and "Total Reserved" not in args
        and "Allocated" not in args
        and "Reserved" not in args
        and "total_allocated" not in args
        and "total_reserved" not in args
    ):
        return None, None
    lower = {str(key).strip().lower(): value for key, value in args.items()}
    allocated = None
    reserved = None
    for key in MEMORY_SNAPSHOT_KEYS_ALLOC:
        if key in lower:
            allocated = _as_bytes(lower[key])
            if allocated is not None:
                break
    for key in MEMORY_SNAPSHOT_KEYS_RESERVED:
        if key in lower:
            reserved = _as_bytes(lower[key])
            if reserved is not None:
                break
    if allocated is None and reserved is None:
        return None, None
    if allocated is None:
        allocated = reserved
    if reserved is None:
        reserved = allocated
    return allocated, reserved


def _memory_device(args: dict[str, Any]) -> int:
    lower = {str(key).strip().lower(): value for key, value in args.items()}
    for key in ("device id", "device_id", "device", "gpu"):
        if key in lower:
            parsed = _as_int(lower[key])
            if parsed is not None:
                return parsed
    return 0


def _transfer_bytes(args: dict[str, Any]) -> float:
    lower = {str(key).strip().lower(): value for key, value in args.items()}
    for key in ("bytes", "size", "byte", "transfer size"):
        if key in lower:
            parsed = _as_bytes(lower[key])
            if parsed is not None:
                return parsed
    return 0.0


def _transfer_direction(name: str) -> str:
    lowered = name.lower()
    if "htod" in lowered or "host to device" in lowered or "pinned -> device" in lowered:
        return "h2d"
    if "dtoh" in lowered or "device to host" in lowered or "device -> pinned" in lowered:
        return "dtoh"
    if "dtod" in lowered or "device to device" in lowered:
        return "dtod"
    return "other"


# ---------------------------------------------------------------------------
# Streaming event iterator
# ---------------------------------------------------------------------------


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="strict")  # type: ignore[return-value]
    return path.open("r", encoding="utf-8", errors="strict")


def _open_binary(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _find_trace_events_array(text: str, start: int, state: dict[str, bool], fill) -> int:
    """Return the index just after the top-level ``"traceEvents": [`` token."""

    pattern = re.compile(r'"traceEvents"\s*:\s*\[')
    search_from = start
    while True:
        match = pattern.search(text, search_from)
        if match:
            return match.end()
        if state["eof"]:
            raise TraceParseError('missing top-level "traceEvents" array')
        search_from = max(start, len(text) - 128)
        fill()
        if len(text) > 64 * 1024 * 1024:
            raise TraceParseError('top-level "traceEvents" key not found in first 64 MB')


def _iter_events_fallback(path: Path, chunk_size: int, max_event_bytes: int) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    with _open_text(path) as handle:
        buffer = ""
        pos = 0
        state = {"eof": False}

        def fill() -> None:
            nonlocal buffer
            chunk = handle.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                state["eof"] = True

        fill()

        # Skip BOM / leading whitespace.
        while True:
            while pos < len(buffer) and buffer[pos] in " \t\r\n\ufeff":
                pos += 1
            if pos < len(buffer):
                break
            if state["eof"]:
                raise TraceParseError("trace is empty")
            fill()

        if buffer[pos] == "[":
            pos += 1
        elif buffer[pos] == "{":
            pos = _find_trace_events_array(buffer, pos, state, fill)
        else:
            raise TraceParseError(f"unexpected top-level token {buffer[pos]!r}")

        last_was_comma = False
        while True:
            # Skip whitespace and item separators.
            while pos < len(buffer) and buffer[pos] in " \t\r\n":
                pos += 1
            if pos < len(buffer) and buffer[pos] == ",":
                last_was_comma = True
                pos += 1
                continue
            if pos >= len(buffer):
                if state["eof"]:
                    raise TraceParseError("unexpected end of traceEvents array")
                fill()
                continue
            if buffer[pos] == "]":
                if last_was_comma:
                    raise TraceParseError("trailing comma in traceEvents array")
                return
            if buffer[pos] != "{":
                raise TraceParseError(f"expected a trace event object, found {buffer[pos]!r}")

            try:
                event, end = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError as exc:
                if not state["eof"] and len(buffer) - pos <= max_event_bytes:
                    # The object is probably truncated at the chunk boundary.
                    fill()
                    continue
                raise TraceParseError(
                    f"invalid JSON event: {exc.msg}", line=exc.lineno
                ) from exc

            last_was_comma = False
            yield event
            pos = end

            # Keep the working buffer bounded; raw_decode offsets are relative.
            if pos > chunk_size * 2:
                buffer = buffer[pos:]
                pos = 0


def _iter_events_ijson(path: Path) -> Iterator[Any]:
    import ijson  # imported lazily so the fallback works without it

    with _open_binary(path) as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == b"\xef":
            # ijson cannot consume a UTF-8 BOM; use the fallback parser.
            raise TraceParseError("UTF-8 BOM is not supported by ijson backend")
        prefix = "item" if first == b"[" else "traceEvents.item"
        try:
            yield from ijson.items(handle, prefix, use_float=True)
        except TraceParseError:
            raise
        except Exception as exc:  # ijson raises several unrelated exception types
            raise TraceParseError(f"ijson parse failure: {exc}") from exc


def iter_trace_events(
    path: str | Path,
    *,
    chunk_size: int = 1024 * 1024,
    max_event_bytes: int = 64 * 1024 * 1024,
    prefer_ijson: bool = True,
) -> Iterator[Any]:
    """Yield raw trace event dictionaries without loading the whole file."""

    trace_path = Path(path)
    if not trace_path.exists():
        raise TraceParseError("trace file does not exist", path=str(trace_path))
    if not trace_path.is_file():
        raise TraceParseError("trace path is not a file", path=str(trace_path))

    if prefer_ijson:
        try:
            import ijson  # noqa: F401
        except ImportError:
            ijson_available = False
        else:
            ijson_available = True
        if ijson_available:
            try:
                yield from _iter_events_ijson(trace_path)
                return
            except TraceParseError as exc:
                if "BOM" not in str(exc):
                    raise
                logger.debug("ijson backend rejected trace, using fallback: %s", exc)

    yield from _iter_events_fallback(trace_path, chunk_size, max_event_bytes)


# ---------------------------------------------------------------------------
# Metadata (best effort, bounded read)
# ---------------------------------------------------------------------------


def _read_metadata(path: Path, max_bytes: int = 2 * 1024 * 1024) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    try:
        with _open_text(path) as handle:
            head = handle.read(max_bytes)
    except (OSError, UnicodeDecodeError):
        return metadata

    schema = re.search(r'"schemaVersion"\s*:\s*(\d+)', head)
    if schema:
        metadata["schema_version"] = int(schema.group(1))

    name = re.search(r'"traceName"\s*:\s*"((?:[^"\\]|\\.)*)"', head)
    if name:
        try:
            metadata["trace_name"] = json.loads(f'"{name.group(1)}"')
        except json.JSONDecodeError:
            metadata["trace_name"] = name.group(1)

    producer = re.search(r'"producer"\s*:\s*"((?:[^"\\]|\\.)*)"', head)
    if producer:
        metadata["producer"] = producer.group(1)

    distributed = re.search(
        r'"distributedInfo"\s*:\s*(\{.*?\})\s*,\s*"traceEvents"',
        head,
        re.DOTALL,
    )
    if distributed:
        try:
            parsed = json.loads(distributed.group(1))
            if isinstance(parsed, dict):
                metadata["distributed_info"] = parsed
        except json.JSONDecodeError:
            pass

    devices = re.search(
        r'"deviceProperties"\s*:\s*(\[.*?\])\s*,\s*"traceEvents"',
        head,
        re.DOTALL,
    )
    if devices:
        try:
            parsed_devices = json.loads(devices.group(1))
            if isinstance(parsed_devices, list):
                metadata["device_properties"] = parsed_devices
        except json.JSONDecodeError:
            pass

    return metadata


# ---------------------------------------------------------------------------
# Accumulator
# ---------------------------------------------------------------------------


class TraceAccumulator:
    """Fold normalized events into bounded aggregates.

    The accumulator keeps only:
      * per-kernel-name totals (bounded by the number of distinct kernels),
      * interval lists for GPU/CPU/step union calculations,
      * memory snapshot samples (bounded by trace length, usually small),
      * a deterministic reservoir sample for the Gantt timeline.
    """

    def __init__(self, *, max_timeline_events: int = 4000, timeline_seed: int = 1729):
        self.data = RawTraceData()
        self.max_timeline_events = max(0, max_timeline_events)
        self._rng = random.Random(timeline_seed)
        self._timeline_seen = 0
        self._current: dict[int, tuple[float, float]] = {}
        self._peak_allocated = 0.0
        self._peak_reserved = 0.0
        self._kernel_display: dict[str, str] = {}

    # -- public API --------------------------------------------------------

    def add_raw(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            self._record_error(f"event is {type(raw).__name__}, expected object")
            return
        try:
            event = self._normalise(raw)
        except (TypeError, ValueError) as exc:
            self._record_error(str(exc))
            return
        if event is None:
            return
        self.data.event_count += 1
        self._fold(event)

    def _normalise(self, raw: dict[str, Any]) -> NormalizedEvent | None:
        name_raw = raw.get("name", "")
        name = name_raw if isinstance(name_raw, str) else str(name_raw or "")
        name = name.strip()
        if "  " in name or "\t" in name or "\n" in name or "\r" in name:
            name = re.sub(r"\s+", " ", name)
        lower_name = name.lower()
        cat_raw = raw.get("cat", raw.get("category", ""))
        cat = (
            cat_raw.strip().lower()
            if isinstance(cat_raw, str)
            else str(cat_raw or "").strip().lower()
        )
        ph_raw = raw.get("ph", "X")
        ph = ph_raw if isinstance(ph_raw, str) and ph_raw else "X"
        args = raw.get("args")
        if not isinstance(args, dict):
            args = {}
        ts_raw = raw.get("ts")
        if ts_raw is None:
            # Metadata and flow events may omit ts; they are not folded.
            if ph in {"M", "s", "f", "t"}:
                return None
            raise ValueError("event is missing a numeric 'ts'")
        if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool):
            ts = float(ts_raw)
        else:
            ts = _as_float(ts_raw)
        if ts is None:
            raise ValueError("event has a non-numeric 'ts'")
        dur_raw = raw.get("dur")
        if isinstance(dur_raw, (int, float)) and not isinstance(dur_raw, bool):
            dur = max(0.0, float(dur_raw))
        else:
            dur = max(0.0, _as_float(dur_raw) or 0.0)
        pid_raw = raw.get("pid")
        tid_raw = raw.get("tid")
        pid = (
            int(pid_raw)
            if isinstance(pid_raw, int) and not isinstance(pid_raw, bool)
            else _as_int(pid_raw)
        )
        tid = (
            int(tid_raw)
            if isinstance(tid_raw, int) and not isinstance(tid_raw, bool)
            else _as_int(tid_raw)
        )
        is_gpu = (
            cat in GPU_CATEGORIES
            or ("annotation" not in cat and cat.startswith("gpu_") and "runtime" not in cat)
            or "kernel" in cat
            or lower_name.startswith("memcpy ")
            or lower_name.startswith("memset ")
        )
        is_cpu_busy = (
            "annotation" not in cat
            and (cat in CPU_BUSY_CATEGORIES or cat.startswith("cpu_"))
        )
        return NormalizedEvent(
            name=name,
            lower_name=lower_name,
            cat=cat,
            is_gpu=is_gpu,
            is_cpu_busy=is_cpu_busy,
            ph=ph,
            ts=ts,
            dur=dur,
            pid=pid,
            tid=tid,
            args=args,
            event_id=str(raw.get("id")) if raw.get("id") is not None else None,
        )

    def _record_error(self, message: str) -> None:
        self.data.parse_error_count += 1
        if len(self.data.parse_errors) < 20:
            self.data.parse_errors.append(message)

    # -- folding -----------------------------------------------------------

    def _fold(self, event: NormalizedEvent) -> None:
        data = self.data
        start = event.ts
        end = event.ts + event.dur

        if data.min_ts is None or start < data.min_ts:
            data.min_ts = start
        if data.max_ts is None or end > data.max_ts:
            data.max_ts = end

        if event.ph != "X" or event.dur <= 0:
            self._maybe_timeline(event)
            return

        cat = event.cat
        name = event.name
        lower_name = event.lower_name

        if "profiler" in lower_name and "step" in lower_name:
            data.step_intervals.append((start, end))
        elif "loader" in lower_name:
            self._aggregate(data.dataloader, name, event.dur)

        if event.is_gpu:
            data.gpu_intervals.append((start, end))
            if cat == "kernel" or "kernel" in cat:
                self._aggregate_kernel(name, event.dur)
            elif "memcpy" in cat or name.lower().startswith("memcpy"):
                direction = _transfer_direction(name)
                entry = data.memcpy.setdefault(
                    direction, {"count": 0.0, "total": 0.0, "min": float("inf"), "max": 0.0, "bytes": 0.0}
                )
                entry["count"] += 1
                entry["total"] += event.dur
                entry["min"] = min(entry["min"], event.dur)
                entry["max"] = max(entry["max"], event.dur)
                entry["bytes"] += _transfer_bytes(event.args)
            elif "memset" in cat or name.lower().startswith("memset"):
                entry = data.memset.setdefault(
                    "total", {"count": 0.0, "total": 0.0, "min": float("inf"), "max": 0.0, "bytes": 0.0}
                )
                entry["count"] += 1
                entry["total"] += event.dur
                entry["min"] = min(entry["min"], event.dur)
                entry["max"] = max(entry["max"], event.dur)
                entry["bytes"] += _transfer_bytes(event.args)

        if event.is_cpu_busy:
            data.cpu_intervals.append((start, end))

        if cat == "cuda_runtime" or "runtime" in cat:
            if "launch" in lower_name:
                data.runtime_launch_count += 1
            if ("cuda" in lower_name or "synchronize" in lower_name) and _SYNC_RE.search(name):
                self._aggregate(data.sync, name, event.dur)

        args = event.args
        if args and (
            "Total Allocated" in args
            or "Total Reserved" in args
            or "Allocated" in args
            or "Reserved" in args
            or "total_allocated" in args
            or "total_reserved" in args
        ):
            allocated, reserved = _memory_snapshot(args)
        else:
            allocated, reserved = None, None
        if allocated is not None or reserved is not None:
            device = _memory_device(event.args)
            alloc = allocated if allocated is not None else reserved
            res = reserved if reserved is not None else allocated
            assert alloc is not None and res is not None
            data.memory_samples.append((start, float(alloc), float(res), device))
            self._current[device] = (float(alloc), float(res))
            self._peak_allocated = max(self._peak_allocated, float(alloc))
            self._peak_reserved = max(self._peak_reserved, float(res))

        self._maybe_timeline(event)

    def _aggregate(self, target: dict[str, dict[str, float]], name: str, dur: float) -> None:
        entry = target.setdefault(
            name or "unknown", {"count": 0.0, "total": 0.0, "min": float("inf"), "max": 0.0}
        )
        entry["count"] += 1
        entry["total"] += dur
        entry["min"] = min(entry["min"], dur)
        entry["max"] = max(entry["max"], dur)

    def _aggregate_kernel(self, name: str, dur: float) -> None:
        # ``name`` is already whitespace-cleaned by _normalise; avoid a second
        # regex pass for the common case.
        key = name
        if key.startswith("void "):
            key = key[5:]
        if "0x" in key:
            key = _HEX_RE.sub("0xADDR", key)
        if "__launch_bounds__" in key:
            key = _LAUNCH_BOUNDS_RE.sub("", key)
        key = key.strip() or "unknown"
        entry = self.data.kernel_totals.get(key)
        if entry is None:
            self.data.kernel_totals[key] = [1.0, dur, dur, dur, 0.0]
            self._kernel_display[key] = name or key
        else:
            entry[0] += 1
            entry[1] += dur
            entry[2] = min(entry[2], dur)
            entry[3] = max(entry[3], dur)
            if not self._kernel_display.get(key):
                self._kernel_display[key] = name or key

    def _maybe_timeline(self, event: NormalizedEvent) -> None:
        if self.max_timeline_events <= 0:
            return
        if event.ph != "X":
            return
        if not (
            event.is_gpu
            or event.cat in CPU_BUSY_CATEGORIES
            or event.cat == "user_annotation"
        ):
            return
        self._timeline_seen += 1
        self.data.timeline_total_events = self._timeline_seen
        record = {
            "ts": event.ts,
            "dur": event.dur,
            "name": event.name,
            "cat": event.cat,
            "pid": event.pid,
            "tid": event.tid,
            "stream": _as_int(event.args.get("stream")),
            "device": _as_int(event.args.get("device")),
        }
        if len(self.data.timeline) < self.max_timeline_events:
            self.data.timeline.append(record)
            return
        index = int(self._rng.random() * self._timeline_seen)
        if index < self.max_timeline_events:
            self.data.timeline[index] = record

    # -- finalisation ------------------------------------------------------

    def finish(self) -> RawTraceData:
        self.data.peak_allocated_bytes = self._peak_allocated
        self.data.peak_reserved_bytes = self._peak_reserved
        # Drop non-finite min sentinels.
        for collection in (self.data.memcpy, self.data.memset, self.data.sync, self.data.dataloader):
            for entry in collection.values():
                if entry.get("min") == float("inf"):
                    entry["min"] = 0.0
        self.data.kernel_display = dict(self._kernel_display)
        return self.data


# ---------------------------------------------------------------------------
# Public parse entry point
# ---------------------------------------------------------------------------


def parse_trace(
    path: str | Path,
    *,
    max_file_bytes: int | None = None,
    max_timeline_events: int = 4000,
    prefer_ijson: bool = True,
    compute_hash: bool = True,
) -> RawTraceData:
    """Parse a trace file into bounded aggregates.

    Raises
    ------
    TraceParseError
        If the file is missing, malformed, or has no usable events.
    TraceTooLargeError
        If ``max_file_bytes`` is set and the file is larger.
    """

    trace_path = Path(path)
    if not trace_path.exists():
        raise TraceParseError("trace file does not exist", path=str(trace_path))
    if not trace_path.is_file():
        raise TraceParseError("trace path is not a file", path=str(trace_path))

    size = trace_path.stat().st_size
    if max_file_bytes is not None and size > max_file_bytes:
        raise TraceTooLargeError(
            f"trace is {size / (1024 * 1024):.1f} MB, limit is "
            f"{max_file_bytes / (1024 * 1024):.1f} MB",
            size_bytes=size,
            limit_bytes=max_file_bytes,
        )

    accumulator = TraceAccumulator(max_timeline_events=max_timeline_events)
    try:
        for raw in iter_trace_events(trace_path, prefer_ijson=prefer_ijson):
            accumulator.add_raw(raw)
    except TraceParseError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise TraceParseError(f"unable to read trace: {exc}", path=str(trace_path)) from exc
    except json.JSONDecodeError as exc:
        raise TraceParseError(f"invalid JSON: {exc.msg}", path=str(trace_path), line=exc.lineno) from exc

    data = accumulator.finish()
    if data.event_count == 0:
        raise TraceParseError("trace contains no usable events", path=str(trace_path))

    data.metadata = _read_metadata(trace_path)
    data.file_size_bytes = size
    if compute_hash:
        data.trace_sha256 = sha256_file(trace_path)
    return data


def trace_size_ok(path: str | Path, max_file_bytes: int | None) -> bool:
    """Return True when *path* is within the configured byte limit."""

    if max_file_bytes is None:
        return True
    try:
        return os.path.getsize(path) <= max_file_bytes
    except OSError:
        return False


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Streaming SHA-256 of the on-disk trace (compressed bytes for .gz)."""

    with Path(path).open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()