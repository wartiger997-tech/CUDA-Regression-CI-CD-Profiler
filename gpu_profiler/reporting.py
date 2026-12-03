"""CI report exporters: JUnit XML, Markdown, HTML and GitHub annotations.

All exporters are dependency-free and deterministic (apart from the timestamp
already present in the ``DiffResult``).
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from .models import DiffResult


def _pct(value: float | None, decimals: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{decimals}f}%"


def _ms(value: float | None, decimals: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{decimals}f} ms"


def _write(path: str | Path, content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


# ---------------------------------------------------------------------------
# JUnit
# ---------------------------------------------------------------------------


def to_junit(result: DiffResult) -> str:
    gate = result.gate
    checks = gate.checks if gate else []
    failures = sum(1 for check in checks if check.status == "failed")
    skipped = sum(1 for check in checks if check.status in {"skipped", "unknown"})
    total = len(checks)
    timestamp = (
        gate.generated_at if gate and isinstance(gate.generated_at, datetime) else datetime.now(timezone.utc)
    ).isoformat()

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<testsuites>",
        (
            f'  <testsuite name="gpu-regression-gate" tests="{total}" '
            f'failures="{failures}" errors="0" skipped="{skipped}" '
            f'timestamp="{escape(timestamp)}">'
        ),
        "    <properties>",
        f'      <property name="summary" value="{escape(result.summary)}"/>',
        (
            f'      <property name="kernel_regression_count" '
            f'value="{result.kernel_regression_count}"/>'
        ),
        (
            f'      <property name="trace_sha256" '
            f'value="{escape(result.trace_sha256 or "")}"/>'
        ),
        "    </properties>",
    ]
    for check in checks:
        lines.append(
            f'    <testcase classname="gpu_profiler.gate" name="{escape(check.name)}">'
        )
        if check.status == "failed":
            lines.append(
                f'      <failure message="{escape(check.detail)}">{escape(check.detail)}</failure>'
            )
        elif check.status in {"skipped", "unknown"}:
            lines.append(
                f'      <skipped message="{escape(check.detail)}"/>'
            )
        lines.append("    </testcase>")
    if not checks:
        lines.append(
            '    <testcase classname="gpu_profiler.gate" name="no-checks-configured"/>'
        )
    lines.extend(
        [
            "  </testsuite>",
            "</testsuites>",
            "",
        ]
    )
    return "\n".join(lines)


def write_junit(result: DiffResult, path: str | Path) -> Path:
    return _write(path, to_junit(result))


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def to_markdown(result: DiffResult) -> str:
    gate = result.gate
    status = "PASS" if gate and gate.passed else "FAIL" if gate else "UNKNOWN"
    lines = [
        "# GPU Regression Report",
        "",
        f"**Gate:** `{status}`  ",
        f"**Summary:** {result.summary}  ",
        f"**Trace SHA-256:** `{result.trace_sha256 or 'n/a'}`  ",
        f"**Generated:** {result.generated_at.isoformat()}",
        "",
        "## KPI deltas",
        "",
        "| Metric | Baseline | Candidate | Delta | Change | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for metric in result.metrics:
        delta = "n/a" if metric.delta is None else f"{metric.delta:+.3f} {metric.unit}".strip()
        lines.append(
            f"| {metric.label} | {metric.baseline if metric.baseline is not None else 'n/a'} | "
            f"{metric.candidate if metric.candidate is not None else 'n/a'} | {delta} | "
            f"{_pct(metric.pct_change)} | {metric.status} |"
        )

    lines.extend(["", "## Gate checks", ""])
    if gate:
        for check in gate.checks:
            lines.append(f"- **{check.name}** [{check.status}] — {check.detail}")
    else:
        lines.append("- no gate configured")

    lines.extend(
        [
            "",
            "## Top kernel regressions",
            "",
            "| Kernel | Baseline | Candidate | Delta | Change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for kernel in result.kernel_regressions[:10]:
        name = kernel.name.replace("|", "\\|")
        lines.append(
            f"| `{name}` | {_ms(kernel.baseline_ms)} | {_ms(kernel.candidate_ms)} | "
            f"{kernel.delta_ms:+.3f} ms | {_pct(kernel.pct_change)} |"
        )
    if not result.kernel_regressions:
        lines.append("| — | — | — | — | — |")

    if result.new_findings:
        lines.extend(["", "## New advisor findings", ""])
        for finding in result.new_findings:
            lines.append(f"- **{finding.severity.upper()} {finding.id}** — {finding.detail}")

    lines.extend(
        [
            "",
            "## Advisor findings",
            "",
        ]
    )
    for finding in result.advisor.findings:
        lines.append(f"- **{finding.severity.upper()} {finding.id}** — {finding.detail}")
    if not result.advisor.findings:
        lines.append("- no findings")
    lines.append("")
    return "\n".join(lines)


def write_markdown(result: DiffResult, path: str | Path) -> Path:
    return _write(path, to_markdown(result))


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_HTML_CSS = """
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#05070d;color:#e2e8f0;font-family:Inter,ui-sans-serif,system-ui,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:40px 20px}
h1{font-size:30px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:18px;margin:28px 0 10px}
.sub{color:#94a3b8;font-size:13px}
.pass{color:#34d399}.fail{color:#fb7185}.warn{color:#fbbf24}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-top:20px}
.card{border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.035);border-radius:14px;padding:14px}
.card .label{font-size:10px;text-transform:uppercase;letter-spacing:.16em;color:#64748b}
.card .value{font-size:22px;font-weight:600;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.07)}
th{color:#64748b;font-weight:500;text-transform:uppercase;font-size:10px;letter-spacing:.12em}
td.num{text-align:right;font-family:ui-monospace,monospace}
code{font-family:ui-monospace,monospace;font-size:11px;color:#a5b4fc}
.badge{display:inline-block;border:1px solid rgba(255,255,255,.12);border-radius:999px;padding:2px 8px;font-size:10px}
.footer{margin-top:32px;color:#475569;font-size:11px}
"""


def to_html(result: DiffResult) -> str:
    gate = result.gate
    status = "PASS" if gate and gate.passed else "FAIL" if gate else "UNKNOWN"
    status_class = "pass" if status == "PASS" else "fail" if status == "FAIL" else "warn"
    cards: list[str] = []
    for metric in result.metrics:
        delta = "n/a" if metric.delta is None else f"{metric.delta:+.3f} {metric.unit}".strip()
        cards.append(
            f'<div class="card"><div class="label">{escape(metric.label)}</div>'
            f'<div class="value">{escape(str(metric.candidate if metric.candidate is not None else "n/a"))}</div>'
            f'<div class="sub">{escape(delta)} · {_pct(metric.pct_change)}</div></div>'
        )
    rows: list[str] = []
    for metric in result.metrics:
        rows.append(
            f"<tr><td>{escape(metric.label)}</td>"
            f'<td class="num">{escape(str(metric.baseline if metric.baseline is not None else "n/a"))}</td>'
            f'<td class="num">{escape(str(metric.candidate if metric.candidate is not None else "n/a"))}</td>'
            f'<td class="num">{escape(f"{metric.delta:+.3f}" if metric.delta is not None else "n/a")}</td>'
            f'<td class="num">{_pct(metric.pct_change)}</td>'
            f"<td>{escape(metric.status)}</td></tr>"
        )
    kernel_rows: list[str] = []
    for kernel in result.kernel_regressions[:10]:
        kernel_rows.append(
            f"<tr><td><code>{escape(kernel.name)}</code></td>"
            f'<td class="num">{_ms(kernel.baseline_ms)}</td>'
            f'<td class="num">{_ms(kernel.candidate_ms)}</td>'
            f'<td class="num">{kernel.delta_ms:+.3f} ms</td>'
            f'<td class="num">{_pct(kernel.pct_change)}</td></tr>'
        )
    findings: list[str] = []
    for finding in result.advisor.findings:
        findings.append(
            f'<div class="card" style="margin-bottom:8px"><span class="badge {escape(finding.severity)}">'
            f'{escape(finding.severity.upper())}</span> <strong>{escape(finding.title)}</strong>'
            f'<div class="sub" style="margin-top:6px">{escape(finding.detail)}</div>'
            f'<div class="sub" style="margin-top:4px">→ {escape(finding.recommendation)}</div></div>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU Regression Report</title><style>{_HTML_CSS}</style></head>
<body><div class="wrap">
<h1>GPU Regression Report</h1>
<div class="sub">{escape(result.summary)}</div>
<div class="sub" style="margin-top:4px">Trace SHA-256: <code>{escape(result.trace_sha256 or 'n/a')}</code></div>
<div style="margin-top:12px"><span class="badge {status_class}">GATE {status}</span>
<span class="badge">exit {gate.exit_code if gate else 'n/a'}</span></div>
<div class="cards">{''.join(cards)}</div>
<h2>KPI deltas</h2>
<table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>Change</th><th>Status</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>Top kernel regressions</h2>
<table><thead><tr><th>Kernel</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>Change</th></tr></thead>
<tbody>{''.join(kernel_rows) or '<tr><td colspan="5">No kernel regressions</td></tr>'}</tbody></table>
<h2>Bottleneck advisor</h2>
{''.join(findings) or '<div class="sub">No findings</div>'}
<div class="footer">Generated by gpu-ci-profiler · {escape(result.generated_at.isoformat())}</div>
</div></body></html>"""


def write_html(result: DiffResult, path: str | Path) -> Path:
    return _write(path, to_html(result))


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def to_csv(result: DiffResult) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "key",
            "name",
            "family",
            "baseline_ms",
            "candidate_ms",
            "delta_ms",
            "pct_change",
            "baseline_count",
            "candidate_count",
            "status",
        ]
    )
    for kernel in result.kernel_regressions + result.kernel_improvements:
        writer.writerow(
            [
                kernel.key,
                kernel.name,
                kernel.family,
                f"{kernel.baseline_ms:.6f}",
                f"{kernel.candidate_ms:.6f}",
                f"{kernel.delta_ms:.6f}",
                "" if kernel.pct_change is None else f"{kernel.pct_change:.6f}",
                kernel.baseline_count,
                kernel.candidate_count,
                kernel.status,
            ]
        )
    return buffer.getvalue()


def write_csv(result: DiffResult, path: str | Path) -> Path:
    return _write(path, to_csv(result))


# ---------------------------------------------------------------------------
# GitHub Actions annotations
# ---------------------------------------------------------------------------


def _escape_annotation(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def to_github_annotations(result: DiffResult, *, file: str | None = None) -> str:
    lines: list[str] = []
    location = f",file={file}" if file else ""
    gate = result.gate
    if gate and not gate.passed:
        for check in gate.checks:
            if check.status == "failed":
                lines.append(
                    f"::error{location} title=GPU regression ({check.name})::"
                    f"{_escape_annotation(check.detail)}"
                )
        lines.append(
            f"::error{location} title=GPU CI gate failed::"
            f"{_escape_annotation(result.summary)}"
        )
    elif gate:
        lines.append(f"::notice{location} title=GPU CI gate passed::{_escape_annotation(result.summary)}")
    for finding in result.new_findings:
        lines.append(
            f"::warning{location} title=New bottleneck ({finding.id})::"
            f"{_escape_annotation(finding.detail)}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def write_github_annotations(
    result: DiffResult, path: str | Path, *, file: str | None = None
) -> Path:
    return _write(path, to_github_annotations(result, file=file))