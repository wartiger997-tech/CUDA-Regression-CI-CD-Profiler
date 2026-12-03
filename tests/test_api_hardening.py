from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from gpu_profiler.api import create_app


def test_request_id_and_metrics() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers.get("x-request-id")
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "gpu_profiler_requests" in metrics.text


def test_api_key_auth(monkeypatch) -> None:
    monkeypatch.setenv("GPU_PROF_API_KEY", "secret")
    client = TestClient(create_app())
    assert client.get("/api/traces").status_code == 401
    ok = client.get("/api/traces", headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
    bearer = client.get("/api/traces", headers={"Authorization": "Bearer secret"})
    assert bearer.status_code == 200
    assert client.get("/health").status_code == 200


def test_rate_limit(monkeypatch) -> None:
    monkeypatch.setenv("GPU_PROF_RATE_LIMIT_PER_MIN", "1")
    client = TestClient(create_app())
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 429


def test_sqlite_backend(monkeypatch, tmp_path: Path, base_trace: Path) -> None:
    monkeypatch.setenv("GPU_PROF_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("GPU_PROF_STORE_PATH", str(tmp_path / "api.sqlite3"))
    client = TestClient(create_app())
    response = client.post(
        "/api/traces",
        files={"file": (base_trace.name, base_trace.read_bytes(), "application/json")},
    )
    assert response.status_code == 200
    trace_id = response.json()["id"]
    assert client.get(f"/api/traces/{trace_id}").status_code == 200


def test_gpu_series_endpoints() -> None:
    client = TestClient(create_app())
    assert client.get("/api/gpu/series").json()["count"] == 0
    assert client.delete("/api/gpu/series").json()["cleared"] is True