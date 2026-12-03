"""FastAPI service for trace upload, analysis, diffing and CI checks.

The service is stateless with respect to the filesystem: uploads are streamed to
a temporary file, parsed in a worker thread, reduced to bounded metrics, and the
temporary file is deleted.  A small in-memory TTL store keeps recent summaries
so the dashboard can diff two uploads by id.

Environment variables
---------------------
GPU_PROF_UPLOAD_LIMIT_MB          default 1024
GPU_PROF_TRACE_STORE_TTL_SECONDS  default 3600
GPU_PROF_TRACE_STORE_MAX          default 100
GPU_PROF_MAX_TIMELINE_EVENTS      default 4000
GPU_PROF_CORS_ORIGINS             comma-separated, default localhost:3000
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__  # noqa: E402
from .advisor import AdvisorConfig
from .analyzer import analyze_trace
from .collector import GpuSeriesStore, collect_into_store, nvml_available, sample_once
from .diff import build_diff
from .errors import TraceParseError, TraceTooLargeError
from .gate import GateConfig
from .models import (
    ConfigResponse,
    DiffResult,
    GpuCollectionResponse,
    HealthResponse,
    TraceSummary,
)
from .store import SQLiteTraceStore
from .version import SCHEMA_VERSION

logger = logging.getLogger(__name__)

DEFAULT_CORS = "http://localhost:3000,http://127.0.0.1:3000"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _cors_origins() -> list[str]:
    raw = os.environ.get("GPU_PROF_CORS_ORIGINS", DEFAULT_CORS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class TraceStore:
    """Bounded TTL store for parsed trace summaries."""

    def __init__(self, ttl_seconds: int, max_entries: int):
        self.ttl_seconds = max(1, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self._entries: OrderedDict[str, tuple[float, TraceSummary]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = time.time()
        expired = [key for key, (created, _) in self._entries.items() if now - created > self.ttl_seconds]
        for key in expired:
            self._entries.pop(key, None)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def put(self, summary: TraceSummary) -> None:
        with self._lock:
            self._entries[summary.id] = (time.time(), summary)
            self._entries.move_to_end(summary.id)
            self._purge()

    def get(self, trace_id: str) -> TraceSummary | None:
        with self._lock:
            self._purge()
            item = self._entries.get(trace_id)
            if item is None:
                return None
            self._entries.move_to_end(trace_id)
            return item[1]

    def list(self) -> list[TraceSummary]:
        with self._lock:
            self._purge()
            return [summary for _, summary in self._entries.values()]

    def delete(self, trace_id: str) -> bool:
        with self._lock:
            self._purge()
            return self._entries.pop(trace_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            self._purge()
            return len(self._entries)


class DiffRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    max_latency_increase_pct: float = Field(default=5.0, ge=0)
    max_step_time_ms: float | None = Field(default=None, ge=0)
    max_vram_increase_pct: float = Field(default=5.0, ge=0)
    max_kernel_regression_pct: float = Field(default=10.0, ge=0)
    max_kernel_regression_ms: float = Field(default=5.0, ge=0)
    max_kernel_regressions: int | None = Field(default=None, ge=0)
    max_severity_score: float | None = Field(default=None, ge=0, le=100)
    kernel_min_regression_ms: float = Field(default=1.0, ge=0)
    max_gpu_active_decrease_pp: float | None = Field(default=None, ge=0)
    max_cpu_idle_increase_pp: float | None = Field(default=None, ge=0)
    fail_on: list[str] | None = None
    kernel_match: str = Field(default="normalized")
    top_k: int = Field(default=10, ge=1, le=100)


def _gate_config_from_values(values: dict[str, Any]) -> GateConfig:
    try:
        return GateConfig.from_mapping(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _save_upload(file: UploadFile, max_bytes: int) -> tuple[Path, int, str]:
    original = Path(file.filename or "trace.json").name
    if not original:
        original = "trace.json"
    suffix = Path(original).suffix.lower()
    if suffix not in {".json", ".gz"}:
        suffix = ".json"
    fd, name = tempfile.mkstemp(prefix="gpu-prof-upload-", suffix=suffix)
    handle = os.fdopen(fd, "w+b")
    path = Path(name)
    size = 0
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"upload exceeds the {max_bytes / (1024 * 1024):.0f} MB limit "
                        f"(received at least {size / (1024 * 1024):.1f} MB)"
                    ),
                )
            handle.write(chunk)
    except Exception:
        handle.close()
        path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    handle.close()
    return path, size, original


async def _analyze_upload(
    file: UploadFile, *, max_bytes: int, max_timeline_events: int
) -> tuple[TraceSummary, Path, int]:
    path, size, original = await _save_upload(file, max_bytes)
    try:
        metrics, advisor = await run_in_threadpool(
            analyze_trace,
            path,
            max_file_bytes=max_bytes,
            max_timeline_events=max_timeline_events,
        )
    except TraceTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except TraceParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("trace analysis failed")
        raise HTTPException(status_code=500, detail=f"analysis failed: {exc}") from exc
    summary = TraceSummary(
        id=uuid.uuid4().hex,
        filename=original,
        size_bytes=size,
        created_at=datetime.now(timezone.utc),
        metrics=metrics,
        advisor=advisor,
    )
    return summary, path, size


def _summary_without_timeline(summary: TraceSummary) -> TraceSummary:
    return summary.model_copy(
        update={"metrics": summary.metrics.model_copy(update={"timeline": []})}
    )


def create_app() -> FastAPI:
    upload_limit_mb = _env_int("GPU_PROF_UPLOAD_LIMIT_MB", 1024)
    max_bytes = upload_limit_mb * 1024 * 1024
    store_backend = os.environ.get("GPU_PROF_STORE_BACKEND", "memory").lower()
    ttl_seconds = _env_int("GPU_PROF_TRACE_STORE_TTL_SECONDS", 3600)
    max_entries = _env_int("GPU_PROF_TRACE_STORE_MAX", 100)
    if store_backend == "sqlite":
        store = SQLiteTraceStore(
            os.environ.get("GPU_PROF_STORE_PATH", "/tmp/gpu-prof-traces.sqlite3"),
            ttl_seconds=ttl_seconds,
            max_entries=max_entries,
        )
    else:
        store = TraceStore(ttl_seconds=ttl_seconds, max_entries=max_entries)
    gpu_series = GpuSeriesStore(
        maxlen=_env_int("GPU_PROF_GPU_SERIES_MAX", 2000)
    )
    counters: dict[str, int] = {"requests": 0, "errors": 0, "uploads": 0, "diffs": 0}
    counters_lock = threading.Lock()
    rate_limit = _env_int("GPU_PROF_RATE_LIMIT_PER_MIN", 0)
    rate_buckets: dict[str, list[float]] = {}
    rate_lock = threading.Lock()
    api_key = os.environ.get("GPU_PROF_API_KEY")
    max_timeline_events = _env_int("GPU_PROF_MAX_TIMELINE_EVENTS", 4000)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "gpu-prof API ready (upload limit %s MB, store max %s)",
            upload_limit_mb,
            store.max_entries,
        )
        yield
        close = getattr(store, "close", None)
        if callable(close):
            close()
        logger.info("gpu-prof API shutting down")

    app = FastAPI(
        title="PyTorch/CUDA Performance & CI Regression Profiler",
        version=__version__,
        description=(
            "Streaming torch.profiler ingestion, deterministic baseline/candidate diffing, "
            "bottleneck advisor and CI regression gate."
        ),
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.gpu_series = gpu_series
    app.state.counters = counters
    app.state.upload_limit_mb = upload_limit_mb
    app.state.max_timeline_events = max_timeline_events

    @app.middleware("http")
    async def _request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        client = request.client.host if request.client else "unknown"
        if rate_limit > 0:
            now = time.time()
            with rate_lock:
                bucket = rate_buckets.setdefault(client, [now, 0])
                if now - bucket[0] > 60:
                    bucket[0] = now
                    bucket[1] = 0
                bucket[1] += 1
                if bucket[1] > rate_limit:
                    with counters_lock:
                        counters["errors"] += 1
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "rate limit exceeded"},
                        headers={"X-Request-ID": request_id},
                    )
        if api_key and request.url.path not in {
            "/health",
            "/docs",
            "/openapi.json",
            "/redoc",
            "/metrics",
        }:
            provided = request.headers.get("x-api-key")
            if not provided:
                auth = request.headers.get("authorization", "")
                if auth.lower().startswith("bearer "):
                    provided = auth[7:]
            if provided != api_key:
                with counters_lock:
                    counters["errors"] += 1
                return JSONResponse(
                    status_code=401,
                    content={"detail": "invalid or missing API key"},
                    headers={"X-Request-ID": request_id},
                )
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            with counters_lock:
                counters["errors"] += 1
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with counters_lock:
            counters["requests"] += 1
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = f"app;dur={elapsed_ms:.1f}"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(TraceParseError)
    async def _trace_parse_handler(_request: Request, exc: TraceParseError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(TraceTooLargeError)
    async def _trace_large_handler(_request: Request, exc: TraceTooLargeError):
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        import fastapi
        import numpy
        import pandas

        return HealthResponse(
            schema_version=SCHEMA_VERSION,
            version=__version__,
            python=sys.version.split()[0],
            pandas=pandas.__version__,
            numpy=numpy.__version__,
            fastapi=fastapi.__version__,
            nvml_available=nvml_available(),
            upload_limit_mb=upload_limit_mb,
            trace_store_size=len(store),
            store_backend=store_backend,
        )

    @app.get("/metrics", tags=["meta"])
    def metrics() -> PlainTextResponse:
        with counters_lock:
            snapshot = dict(counters)
        lines = [
            "# HELP gpu_profiler_requests Total HTTP requests",
            "# TYPE gpu_profiler_requests counter",
            f"gpu_profiler_requests {snapshot['requests']}",
            "# HELP gpu_profiler_errors Total HTTP errors",
            "# TYPE gpu_profiler_errors counter",
            f"gpu_profiler_errors {snapshot['errors']}",
            "# HELP gpu_profiler_uploads Total trace uploads",
            "# TYPE gpu_profiler_uploads counter",
            f"gpu_profiler_uploads {snapshot['uploads']}",
            "# HELP gpu_profiler_diffs Total diffs",
            "# TYPE gpu_profiler_diffs counter",
            f"gpu_profiler_diffs {snapshot['diffs']}",
            "# HELP gpu_profiler_trace_store_size Current trace store size",
            "# TYPE gpu_profiler_trace_store_size gauge",
            f"gpu_profiler_trace_store_size {len(store)}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/", tags=["meta"])
    def root() -> dict[str, Any]:
        return {
            "service": "gpu-ci-profiler",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "endpoints": [
                "POST /api/traces",
                "GET /api/traces",
                "GET /api/traces/{id}",
                "DELETE /api/traces/{id}",
                "POST /api/diff",
                "POST /api/diff/upload",
                "POST /api/check",
                "GET /api/gpu",
                "GET /api/gpu/series",
                "POST /api/gpu/collect",
                "GET /api/config",
                "GET /metrics",
            ],
        }

    @app.get("/api/config", response_model=ConfigResponse, tags=["meta"])
    def config() -> ConfigResponse:
        return ConfigResponse(
            schema_version=SCHEMA_VERSION,
            upload_limit_mb=upload_limit_mb,
            trace_store_ttl_seconds=store.ttl_seconds,
            trace_store_max_entries=store.max_entries,
            cors_origins=_cors_origins(),
            advisor=AdvisorConfig().to_dict(),
            gate_defaults=GateConfig().to_dict(),
            store_backend=store_backend,
        )

    @app.post("/api/traces", response_model=TraceSummary, tags=["traces"])
    async def upload_trace(
        file: UploadFile = File(...),
        include_timeline: bool = Form(True),
    ) -> TraceSummary:
        summary, path, _size = await _analyze_upload(
            file, max_bytes=max_bytes, max_timeline_events=max_timeline_events
        )
        path.unlink(missing_ok=True)
        store.put(summary)
        with counters_lock:
            counters["uploads"] += 1
        if not include_timeline:
            summary = _summary_without_timeline(summary)
        return summary

    @app.get("/api/traces", response_model=list[TraceSummary], tags=["traces"])
    def list_traces(
        include_timeline: bool = Query(False),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> list[TraceSummary]:
        summaries = store.list()[offset : offset + limit]
        if include_timeline:
            return summaries
        return [_summary_without_timeline(summary) for summary in summaries]

    @app.get("/api/traces/{trace_id}", response_model=TraceSummary, tags=["traces"])
    def get_trace(
        trace_id: str, include_timeline: bool = Query(True)
    ) -> TraceSummary:
        summary = store.get(trace_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="trace id not found or expired")
        return summary if include_timeline else _summary_without_timeline(summary)

    @app.delete("/api/traces/{trace_id}", tags=["traces"])
    def delete_trace(trace_id: str) -> dict[str, Any]:
        if not store.delete(trace_id):
            raise HTTPException(status_code=404, detail="trace id not found or expired")
        return {"deleted": trace_id}

    def _diff_from_ids(request: DiffRequest) -> DiffResult:
        baseline = store.get(request.baseline_id)
        candidate = store.get(request.candidate_id)
        if baseline is None:
            raise HTTPException(status_code=404, detail="baseline trace id not found or expired")
        if candidate is None:
            raise HTTPException(status_code=404, detail="candidate trace id not found or expired")
        config = _gate_config_from_values(request.model_dump())
        return build_diff(
            baseline.metrics,
            candidate.metrics,
            baseline.advisor,
            candidate.advisor,
            config=config,
            baseline_id=baseline.id,
            candidate_id=candidate.id,
            baseline_name=baseline.filename,
            candidate_name=candidate.filename,
        )

    @app.post("/api/diff", response_model=DiffResult, tags=["diff"])
    def diff_by_id(request: DiffRequest) -> DiffResult:
        result = _diff_from_ids(request)
        with counters_lock:
            counters["diffs"] += 1
        return result

    @app.post("/api/diff/upload", response_model=DiffResult, tags=["diff"])
    async def diff_upload(
        baseline: UploadFile = File(...),
        candidate: UploadFile = File(...),
        max_latency_increase_pct: float = Form(5.0),
        max_step_time_ms: float | None = Form(None),
        max_p95_latency_increase_pct: float | None = Form(None),
        max_p99_latency_increase_pct: float | None = Form(None),
        max_vram_increase_pct: float = Form(5.0),
        max_kernel_regression_pct: float = Form(10.0),
        max_kernel_regression_ms: float = Form(5.0),
        max_kernel_regressions: int | None = Form(None),
        max_severity_score: float | None = Form(None),
        kernel_min_regression_ms: float = Form(1.0),
        fail_on: str = Form("latency,vram,kernel"),
        kernel_match: str = Form("normalized"),
        top_k: int = Form(10),
    ) -> DiffResult:
        base_summary, base_path, _ = await _analyze_upload(
            baseline, max_bytes=max_bytes, max_timeline_events=max_timeline_events
        )
        cand_summary, cand_path, _ = await _analyze_upload(
            candidate, max_bytes=max_bytes, max_timeline_events=max_timeline_events
        )
        try:
            config = _gate_config_from_values(
                {
                    "max_latency_increase_pct": max_latency_increase_pct,
                    "max_step_time_ms": max_step_time_ms,
                    "max_p95_latency_increase_pct": max_p95_latency_increase_pct,
                    "max_p99_latency_increase_pct": max_p99_latency_increase_pct,
                    "max_vram_increase_pct": max_vram_increase_pct,
                    "max_kernel_regression_pct": max_kernel_regression_pct,
                    "max_kernel_regression_ms": max_kernel_regression_ms,
                    "max_kernel_regressions": max_kernel_regressions,
                    "max_severity_score": max_severity_score,
                    "kernel_min_regression_ms": kernel_min_regression_ms,
                    "fail_on": fail_on,
                    "kernel_match": kernel_match,
                    "top_k": top_k,
                }
            )
            result = build_diff(
                base_summary.metrics,
                cand_summary.metrics,
                base_summary.advisor,
                cand_summary.advisor,
                config=config,
                baseline_name=base_summary.filename,
                candidate_name=cand_summary.filename,
            )
        finally:
            base_path.unlink(missing_ok=True)
            cand_path.unlink(missing_ok=True)
        store.put(base_summary)
        store.put(cand_summary)
        return result

    @app.post("/api/check", tags=["diff"])
    async def check_upload(
        baseline: UploadFile = File(...),
        candidate: UploadFile = File(...),
        max_latency_increase_pct: float = Form(5.0),
        max_step_time_ms: float | None = Form(None),
        max_p95_latency_increase_pct: float | None = Form(None),
        max_p99_latency_increase_pct: float | None = Form(None),
        max_vram_increase_pct: float = Form(5.0),
        max_kernel_regression_pct: float = Form(10.0),
        max_kernel_regression_ms: float = Form(5.0),
        max_kernel_regressions: int | None = Form(None),
        max_severity_score: float | None = Form(None),
        kernel_min_regression_ms: float = Form(1.0),
        fail_on: str = Form("latency,vram,kernel"),
        kernel_match: str = Form("normalized"),
        top_k: int = Form(10),
    ) -> DiffResult:
        """Run the CI gate; HTTP 200 is returned even when the gate fails.

        The ``gate.passed`` / ``gate.exit_code`` fields carry the CI verdict so
        callers can decide whether to fail their own request.
        """

        return await diff_upload(
            baseline=baseline,
            candidate=candidate,
            max_latency_increase_pct=max_latency_increase_pct,
            max_step_time_ms=max_step_time_ms,
            max_p95_latency_increase_pct=max_p95_latency_increase_pct,
            max_p99_latency_increase_pct=max_p99_latency_increase_pct,
            max_vram_increase_pct=max_vram_increase_pct,
            max_kernel_regression_pct=max_kernel_regression_pct,
            max_kernel_regression_ms=max_kernel_regression_ms,
            max_kernel_regressions=max_kernel_regressions,
            max_severity_score=max_severity_score,
            kernel_min_regression_ms=kernel_min_regression_ms,
            fail_on=fail_on,
            kernel_match=kernel_match,
            top_k=top_k,
        )

    @app.get("/api/gpu", response_model=GpuCollectionResponse, tags=["hardware"])
    def gpu_sample() -> GpuCollectionResponse:
        return sample_once()

    @app.get("/api/gpu/series", tags=["hardware"])
    def gpu_series_list(
        limit: int = Query(1000, ge=1, le=10000)
    ) -> dict[str, Any]:
        samples = gpu_series.snapshot()[-limit:]
        return {"count": len(samples), "samples": [item.model_dump(mode="json") for item in samples]}

    @app.post("/api/gpu/collect", tags=["hardware"])
    async def gpu_collect(
        duration: float = Form(10.0),
        interval: float = Form(1.0),
        device: int | None = Form(None),
    ) -> dict[str, Any]:
        if duration < 0 or duration > 3600:
            raise HTTPException(status_code=422, detail="duration must be between 0 and 3600 seconds")
        if interval <= 0:
            raise HTTPException(status_code=422, detail="interval must be > 0")
        written = await run_in_threadpool(
            collect_into_store,
            gpu_series,
            duration=duration,
            interval=interval,
            device_index=device,
        )
        samples = gpu_series.snapshot()
        return {
            "written": written,
            "count": len(samples),
            "samples": [item.model_dump(mode="json") for item in samples],
        }

    @app.delete("/api/gpu/series", tags=["hardware"])
    def gpu_series_clear() -> dict[str, Any]:
        gpu_series.clear()
        return {"cleared": True}

    return app


app = create_app()