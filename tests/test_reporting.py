from __future__ import annotations

from pathlib import Path

from gpu_profiler.diff import diff_from_paths
from gpu_profiler.reporting import (
    to_github_annotations,
    to_html,
    to_junit,
    to_markdown,
    write_html,
    write_junit,
    write_markdown,
)


def test_junit_report(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    xml = to_junit(diff)
    assert xml.startswith("<?xml")
    assert 'name="gpu-regression-gate"' in xml
    assert "<failure" in xml
    assert "kernel" in xml
    assert xml.rstrip().endswith("</testsuites>")


def test_markdown_report(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    markdown = to_markdown(diff)
    assert "# GPU Regression Report" in markdown
    assert "**Gate:** `FAIL`" in markdown
    assert "## KPI deltas" in markdown
    assert "## Top kernel regressions" in markdown
    assert "dataloader_stall" in markdown


def test_html_report(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    html = to_html(diff)
    assert html.startswith("<!doctype html>")
    assert "GPU Regression Report" in html
    assert "GATE FAIL" in html
    assert "<table>" in html


def test_github_annotations(base_trace: Path, candidate_trace: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    annotations = to_github_annotations(diff, file="gpu-report.json")
    assert "::error" in annotations
    assert "file=gpu-report.json" in annotations
    assert "GPU CI gate failed" in annotations


def test_csv_report(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    from gpu_profiler.reporting import to_csv, write_csv

    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    csv_text = to_csv(diff)
    assert csv_text.startswith("key,name,family,baseline_ms")
    assert "candidate_ms" in csv_text
    path = write_csv(diff, tmp_path / "kernels.csv")
    assert path.read_text().splitlines()[0].startswith("key,name,family")


def test_write_reports(base_trace: Path, candidate_trace: Path, tmp_path: Path) -> None:
    diff = diff_from_paths(str(base_trace), str(candidate_trace))
    assert write_junit(diff, tmp_path / "nested" / "junit.xml").exists()
    assert write_markdown(diff, tmp_path / "report.md").exists()
    assert write_html(diff, tmp_path / "report.html").exists()
    assert (tmp_path / "nested" / "junit.xml").read_text().startswith("<?xml")