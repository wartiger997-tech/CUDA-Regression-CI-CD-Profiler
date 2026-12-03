from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "gpu_profiler", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_check_pass(base_trace: Path, improved_trace: Path) -> None:
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--candidate",
        str(improved_trace),
        "--max-vram-increase-pct",
        "5",
        "--max-latency-increase-pct",
        "5",
    )
    assert result.returncode == 0, result.stderr
    assert "Gate:         PASS" in result.stdout


def test_cli_check_regression_exit_1(base_trace: Path, candidate_trace: Path) -> None:
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--candidate",
        str(candidate_trace),
    )
    assert result.returncode == 1
    assert "Gate:         FAIL" in result.stdout
    assert "Kernel regressions:" in result.stdout


def test_cli_check_json_and_report(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--candidate",
        str(candidate_trace),
        "--json",
        "--report",
        str(report),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["gate"]["exit_code"] == 1
    assert report.exists()
    assert json.loads(report.read_text())["candidate_name"].endswith("candidate.json")


def test_cli_analyze(base_trace: Path) -> None:
    result = _run("analyze", str(base_trace), "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["metrics"]["step_stats"]["count"] == 6
    assert payload["advisor"]["findings"]


def test_cli_sample_synthetic(tmp_path: Path) -> None:
    output = tmp_path / "synthetic.json"
    result = _run("sample", "--synthetic", "--output", str(output), "--steps", "3")
    assert result.returncode == 0, result.stderr
    assert output.exists()
    payload = json.loads(output.read_text())
    assert payload["traceEvents"]


def test_cli_reports_and_annotations(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    markdown = tmp_path / "report.md"
    html = tmp_path / "report.html"
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--candidate",
        str(candidate_trace),
        "--junit",
        str(junit),
        "--markdown",
        str(markdown),
        "--html",
        str(html),
        "--github-annotations",
        "--annotation-file",
        "gpu-report.json",
        "--quiet",
    )
    assert result.returncode == 1
    assert "::error" in result.stdout
    assert "file=gpu-report.json" in result.stdout
    assert junit.read_text().startswith("<?xml")
    assert "# GPU Regression Report" in markdown.read_text()
    assert "<!doctype html>" in html.read_text()


def test_cli_aggregate(base_trace: Path, candidate_trace: Path) -> None:
    result = _run(
        "aggregate",
        "--traces",
        str(base_trace),
        str(candidate_trace),
        str(base_trace),
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["metrics"]["trace_name"] == "aggregate (3 runs)"
    assert payload["advisor"]["findings"] is not None


def test_cli_config_file(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    config = tmp_path / "gate.json"
    config.write_text(
        json.dumps(
            {
                "max_latency_increase_pct": 5.0,
                "max_vram_increase_pct": 0.0,
                "fail_on": "vram",
            }
        )
    )
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--candidate",
        str(candidate_trace),
        "--config",
        str(config),
        "--json",
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["gate"]["failures"] == ["vram"]


def test_cli_repeated_runs_aggregate(
    base_trace: Path, candidate_trace: Path
) -> None:
    result = _run(
        "check",
        "--baseline",
        str(base_trace),
        "--baseline",
        str(base_trace),
        "--candidate",
        str(candidate_trace),
        "--candidate",
        str(candidate_trace),
        "--json",
    )
    assert result.returncode in {0, 1}
    payload = json.loads(result.stdout)
    assert payload["baseline_name"].count(",") == 1


def test_cli_manifest(base_trace: Path, tmp_path: Path) -> None:
    output = tmp_path / "manifest.json"
    result = _run(
        "manifest",
        "--trace",
        str(base_trace),
        "--output",
        str(output),
        "--label",
        "baseline",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text())
    assert payload["label"] == "baseline"
    assert len(payload["trace"]["sha256"]) == 64


def test_cli_missing_file_returns_2(tmp_path: Path) -> None:
    result = _run("analyze", str(tmp_path / "missing.json"))
    assert result.returncode == 2
    assert "error:" in result.stderr


def test_cli_version() -> None:
    result = _run("version")
    assert result.returncode == 0
    assert "gpu-prof" in result.stdout