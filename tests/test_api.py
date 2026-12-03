from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from gpu_profiler.api import create_app


def _client() -> TestClient:
    return TestClient(create_app())


def _upload(client: TestClient, path: Path, **data):
    return client.post(
        "/api/traces",
        files={"file": (path.name, path.read_bytes(), "application/json")},
        data=data,
    )


def test_health_and_config() -> None:
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    config = client.get("/api/config")
    assert config.status_code == 200
    assert config.json()["gate_defaults"]["fail_on"] == ["kernel", "latency", "vram"]


def test_upload_list_get_delete(base_trace: Path) -> None:
    client = _client()
    response = _upload(client, base_trace, include_timeline="false")
    assert response.status_code == 200, response.text
    summary = response.json()
    trace_id = summary["id"]
    assert summary["metrics"]["event_count"] > 0
    assert summary["metrics"]["timeline"] == []

    listed = client.get("/api/traces").json()
    assert any(item["id"] == trace_id for item in listed)

    fetched = client.get(f"/api/traces/{trace_id}").json()
    assert fetched["id"] == trace_id
    assert fetched["metrics"]["timeline"]

    deleted = client.delete(f"/api/traces/{trace_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/traces/{trace_id}").status_code == 404


def test_diff_by_id(base_trace: Path, candidate_trace: Path) -> None:
    client = _client()
    base = _upload(client, base_trace).json()
    cand = _upload(client, candidate_trace).json()
    response = client.post(
        "/api/diff",
        json={
            "baseline_id": base["id"],
            "candidate_id": cand["id"],
            "max_latency_increase_pct": 5,
            "max_vram_increase_pct": 5,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["gate"]["passed"] is False
    assert payload["kernel_regression_count"] > 0


def test_check_upload(base_trace: Path, candidate_trace: Path) -> None:
    client = _client()
    response = client.post(
        "/api/check",
        files={
            "baseline": (base_trace.name, base_trace.read_bytes(), "application/json"),
            "candidate": (candidate_trace.name, candidate_trace.read_bytes(), "application/json"),
        },
        data={"max_vram_increase_pct": "5", "max_latency_increase_pct": "5"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["gate"]["exit_code"] == 1
    assert payload["gate"]["passed"] is False


def test_diff_missing_id_returns_404(base_trace: Path) -> None:
    client = _client()
    base = _upload(client, base_trace).json()
    response = client.post(
        "/api/diff",
        json={"baseline_id": base["id"], "candidate_id": "does-not-exist"},
    )
    assert response.status_code == 404


def test_invalid_trace_returns_400(tmp_path: Path) -> None:
    client = _client()
    bad = tmp_path / "bad.json"
    bad.write_text('{"traceEvents": [}', encoding="utf-8")
    response = _upload(client, bad)
    assert response.status_code == 400
    assert "detail" in response.json()


def test_gpu_endpoint_returns_model() -> None:
    client = _client()
    response = client.get("/api/gpu")
    assert response.status_code == 200
    payload = response.json()
    assert "available" in payload
    assert "samples" in payload


def test_upload_limit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPU_PROF_UPLOAD_LIMIT_MB", "0")
    client = TestClient(create_app())
    path = tmp_path / "x.json"
    path.write_text('{"traceEvents": []}', encoding="utf-8")
    response = _upload(client, path)
    assert response.status_code == 413