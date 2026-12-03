# CUDA-Regression-CI-CD-Profiler

Production-grade **PyTorch/CUDA Performance & CI Regression Profiler**.

It ingests real `torch.profiler.export_chrome_trace` files (50 MB–200 MB, streamed),
diffs a baseline trace against a candidate trace, ranks CUDA-kernel regressions,
runs a deterministic bottleneck advisor, and fails CI when latency, VRAM or kernel
time regress beyond explicit thresholds.

The dashboard is a Next.js / TypeScript / Tailwind / Recharts app with Framer Motion
animations, a CPU/GPU Gantt timeline, KPI delta cards, a sortable kernel diff table
and an advisor panel.

---

## Contents

- [Architecture](#architecture)
- [Install](#install)
- [Quick start](#quick-start)
- [CLI](#cli)
- [CI gate](#ci-gate)
- [Live GPU collection](#live-gpu-collection)
- [FastAPI service](#fastapi-service)
- [Dashboard](#dashboard)
- [Trace ingestion](#trace-ingestion)
- [Metric definitions](#metric-definitions)
- [Bottleneck advisor rules](#bottleneck-advisor-rules)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Docker](#docker)
- [Security & operational notes](#security--operational-notes)
- [License](#license)

---

## Architecture

```
                       ┌────────────────────────────┐
  torch.profiler  ───► │ streaming trace parser     │
  .json / .json.gz     │ ijson → fallback decoder   │
                       └─────────────┬──────────────┘
                                     │ RawTraceData (bounded)
                       ┌─────────────▼──────────────┐
                       │ analyzer (numpy/pandas)    │
                       │ steps, GPU union, VRAM,    │
                       │ kernels, memcpy, sync      │
                       └─────────────┬──────────────┘
                                     │
                 ┌───────────────────┼───────────────────┐
                 ▼                   ▼                   ▼
        ┌────────────────┐  ┌────────────────┐  ┌────────────────┐
        │ advisor        │  │ diff engine    │  │ CI gate        │
        │ deterministic  │  │ exact deltas   │  │ exit 0/1       │
        └────────────────┘  └───────┬────────┘  └────────────────┘
                                     │
                       ┌─────────────▼──────────────┐
                       │ FastAPI + Pydantic         │
                       │ upload / diff / check / gpu│
                       └─────────────┬──────────────┘
                                     │ JSON
                       ┌─────────────▼──────────────┐
                       │ Next.js dashboard          │
                       │ Recharts + Framer Motion   │
                       └────────────────────────────┘
```

Design goals:

- **Streaming, not `json.load`.** A 200 MB trace is decoded one event at a time.
- **Bounded memory.** Only per-kernel aggregates, interval lists, memory snapshots
  and a deterministic reservoir sample for the Gantt are retained.
- **Deterministic.** Fixed rule ids, fixed thresholds, stable sorting. The same
  trace always produces the same findings and the same top-k ranking.
- **CI-first.** `gpu-prof check` has stable exit codes and a machine-readable report.
- **No GPU required for tests.** Synthetic Chrome traces exercise the full pipeline.

Production extras:

- **Kernel identity normalisation** — strips `void`, hex template addresses and
  `__launch_bounds__` noise; optional deterministic fuzzy matching for clone/
  suffix variants (`--kernel-match fuzzy`).
- **CI report exporters** — JUnit XML, Markdown, self-contained HTML, CSV and
  GitHub Actions annotations (`--junit`, `--markdown`, `--html`, `--csv`,
  `--github-annotations`).
- **Noise-resistant gates** — optional p95/p99 latency limits, an absolute
  step-time SLO, a maximum kernel-regression count, and a weighted 0–100
  severity score, plus median aggregation of repeated runs
  (`gpu-prof aggregate`, repeated `--baseline`/`--candidate`).
- **Richer metrics** — throughput (steps/s), GPU efficiency %, and memcpy
  bandwidth, included in KPI deltas and CSV exports.
- **Provenance** — streaming SHA-256 of every analyzed trace, included in reports,
  plus `gpu-prof manifest` lockfiles with git SHA, torch version, host and device.
- **Production API** — SQLite or in-memory trace store, optional API-key auth,
  per-IP rate limiting, request IDs, Prometheus `/metrics`, and live GPU series
  collection (`POST /api/gpu/collect`, `GET /api/gpu/series`).
- **Config & taxonomy** — JSON config files for gate/advisor thresholds, kernel
  family grouping, and schema-versioned reports.
- **Benchmark harness** — `benchmarks/benchmark.py` streams 10–200 MB traces and
  records parse/analyze time and RSS; see [benchmarks/results.md](benchmarks/results.md).

---

## Install

Requires Python 3.10+.

```bash
python -m pip install -e ".[dev]"      # library + tests + lint
python -m pip install -e ".[gpu]"      # optional live NVML collector
python -m pip install -e ".[all]"      # everything
```

The dashboard:

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

---

## Quick start

Generate a real trace from a small PyTorch model (CUDA if available):

```bash
python examples/generate_trace.py --output /tmp/trace.json --steps 12
gpu-prof analyze /tmp/trace.json
```

Generate deterministic synthetic traces (no PyTorch/GPU required):

```bash
gpu-prof sample --synthetic --output /tmp/base.json --steps 8
gpu-prof sample --synthetic --output /tmp/cand.json --steps 8 --regression 1.25
gpu-prof check --baseline /tmp/base.json --candidate /tmp/cand.json
echo $?    # 1 when the candidate regresses
```

Start the API and dashboard:

```bash
gpu-prof serve --port 8000
cd frontend && npm run dev
```

Open `http://localhost:3000`, upload a baseline and candidate, or click **Demo**.

---

## CLI

```text
gpu-prof check --baseline base.json --candidate new.json
               --max-vram-increase-pct 5
               --max-latency-increase-pct 5
               [--max-kernel-regression-pct 10]
               [--max-kernel-regression-ms 5]
               [--max-kernel-regressions 20]
               [--max-severity-score 60]
               [--max-step-time-ms 20]
               [--max-p95-latency-increase-pct 10]
               [--max-p99-latency-increase-pct 15]
               [--kernel-min-regression-ms 1]
               [--fail-on latency,vram,kernel]
               [--kernel-match exact|normalized|fuzzy]
               [--top-k 10] [--json] [--report report.json]
               [--junit junit.xml] [--markdown report.md] [--html report.html]
               [--csv kernels.csv]
               [--github-annotations [--annotation-file gpu-report.json]]
               [--quiet]

gpu-prof analyze trace.json [--json] [--report metrics.json] [--top-k 10]
gpu-prof diff --baseline base.json --candidate new.json [--json]
gpu-prof aggregate --traces run1.json run2.json run3.json --report aggregate.json
gpu-prof manifest --trace trace.json --output manifest.json --label baseline
gpu-prof collect --output live.jsonl --duration 60 --interval 1 [--device 0]
gpu-prof serve [--host 127.0.0.1] [--port 8000] [--reload]
gpu-prof sample --output trace.json [--synthetic] [--steps 12] [--regression 1.2]
gpu-prof version
```

Exit codes:

| code | meaning |
| ---- | ------- |
| 0 | success / gate passed |
| 1 | gate regression (`check` only) |
| 2 | usage, parse, I/O or configuration error |
| 130 | interrupted |

`--json` emits the full `DiffResult` (or metrics + advisor for `analyze`) on stdout.
`--report` writes the same payload to a file. `--quiet` suppresses stdout entirely,
which is useful when only the exit code matters.

---

## CI gate

The gate evaluates only the checks enabled in `--fail-on`:

- `latency` — mean `ProfilerStep` time increase, relative to baseline.
- `latency_absolute` — optional absolute mean step-time SLO (`--max-step-time-ms`).
- `latency_p95` / `latency_p99` — optional tail-latency increase limits.
- `vram` — peak allocated VRAM increase, relative to baseline.
- `kernel` — per-kernel regression, requiring both a minimum absolute delta
  (`--kernel-min-regression-ms`, default 1 ms) and a breach of either the relative
  (`--max-kernel-regression-pct`) or absolute (`--max-kernel-regression-ms`) limit.
  New kernels count as regressions.
- `kernel_count` — optional cap on the number of regressing kernels.
- `severity` — optional weighted 0–100 severity-score ceiling.
- `gpu_active` — optional maximum decrease in GPU active percentage points.
- `cpu_idle` — optional maximum increase in CPU idle bubble percentage points.

Missing metrics are reported as `unknown` and do **not** silently pass as zero.

GitHub Actions example:

```yaml
- name: Generate traces
  run: |
    gpu-prof sample --synthetic --output base.json --steps 8
    gpu-prof sample --synthetic --output cand.json --steps 8 --regression 1.2

- name: GPU regression gate
  run: |
    gpu-prof check \
      --baseline base.json \
      --candidate cand.json \
      --max-vram-increase-pct 5 \
      --max-latency-increase-pct 5 \
      --report gpu-report.json
```

Upload `gpu-report.json` as an artifact to keep the exact deltas and advisor findings.
JUnit / Markdown / HTML reports can be produced in the same invocation:

```bash
gpu-prof check --baseline base.json --candidate cand.json \
  --junit gpu-junit.xml --markdown gpu-report.md --html gpu-report.html
```

---

## Live GPU collection

`pynvml` is optional. On an NVIDIA host:

```bash
python scripts/collect_gpu.py --output live.jsonl --duration 60 --interval 1
# or
gpu-prof collect --output live.json --duration 60 --format json
```

Each sample contains timestamp, GPU/memory utilization, VRAM used/total, power,
temperature, SM/memory clocks and PCIe throughput. Unsupported counters are `null`
rather than fatal. `jsonl` is the default because it streams to disk.

The API exposes a one-shot sample at `GET /api/gpu`.

---

## FastAPI service

| method | path | purpose |
| ------ | ---- | ------- |
| GET | `/health` | version, dependency versions, NVML availability, store size |
| GET | `/api/config` | upload limit, TTL, CORS, advisor/gate defaults |
| POST | `/api/traces` | multipart upload (`file`, `include_timeline`) → `TraceSummary` |
| GET | `/api/traces` | list recent summaries |
| GET | `/api/traces/{id}` | full summary (`include_timeline=true` default) |
| DELETE | `/api/traces/{id}` | evict a summary |
| POST | `/api/diff` | id-based diff with thresholds |
| POST | `/api/diff/upload` | multipart baseline + candidate diff |
| POST | `/api/check` | multipart CI gate (HTTP 200; verdict in `gate`) |
| GET | `/api/gpu` | one-shot NVML sample |

Environment variables:

```text
GPU_PROF_UPLOAD_LIMIT_MB          default 1024
GPU_PROF_TRACE_STORE_TTL_SECONDS  default 3600
GPU_PROF_TRACE_STORE_MAX          default 100
GPU_PROF_MAX_TIMELINE_EVENTS      default 4000
GPU_PROF_CORS_ORIGINS             default http://localhost:3000,http://127.0.0.1:3000
GPU_PROF_STORE_BACKEND            memory | sqlite (default memory)
GPU_PROF_STORE_PATH               SQLite path (default /tmp/gpu-prof-traces.sqlite3)
GPU_PROF_API_KEY                  optional API key for protected endpoints
GPU_PROF_RATE_LIMIT_PER_MIN       optional per-IP request cap
GPU_PROF_GPU_SERIES_MAX           live GPU ring-buffer size (default 2000)
```

Uploads are streamed to a temporary file, size-checked while reading, parsed in a
worker thread, reduced to bounded metrics, and deleted. The dashboard talks to the
API through `NEXT_PUBLIC_API_BASE_URL` (default `http://localhost:8000`).

Interactive docs: `http://localhost:8000/docs`.

---

## Dashboard

- Animated hero with live NVML hardware card (GPU %, temperature, power, VRAM).
- Two drag-and-drop upload slots with threshold controls.
- Gate banner with per-check verdicts and exit code.
- KPI delta cards: step time, GPU active, CPU idle bubble, peak VRAM, kernel regressions.
- CPU/GPU Gantt timeline with zoom, hover inspection and step markers.
- Recharts horizontal kernel-delta chart.
- Searchable, filterable, sortable kernel diff table.
- Advisor panel with new/resolved findings and recommendations.
- Demo dataset so the UI is fully explorable without a backend.
- Responsive, keyboard-accessible, `prefers-reduced-motion` aware.

---

## Trace ingestion

Supported:

- `torch.profiler.export_chrome_trace` (`{"traceEvents": [...]}`)
- bare top-level JSON arrays
- gzip (`.json.gz`)
- `ProfilerStep#N` annotations
- `kernel`, `gpu_memcpy`, `gpu_memset`
- `cuda_runtime` launches and synchronisation calls
- PyTorch memory snapshots (`Total Allocated` / `Total Reserved`)
- flow events and metadata are skipped safely
- malformed events are counted and skipped (up to 20 examples retained)

Backends:

1. **ijson** (Cython) when installed — fastest.
2. **Dependency-free incremental `JSONDecoder`** fallback — works in minimal CI images.

The parser never loads the full document. The working buffer is trimmed as events
are consumed, and a single event larger than 64 MB is rejected rather than buffered
indefinitely.

---

## Metric definitions

| metric | definition |
| ------ | ---------- |
| Step time | mean/median/p90/p99 of `ProfilerStep#N` durations; full trace span if absent |
| GPU Active % | union of GPU kernel/memcpy/memset intervals ÷ trace span × 100 |
| CPU Idle Bubble % | `100 × (1 − |CPU busy ∩ steps| ÷ |steps|)`; CPU busy = `cpu_op`, `cuda_runtime`, `python_function`, `fwdbwd` |
| Peak VRAM | max `Total Allocated` from memory snapshots (GiB, labelled GB) |
| Peak reserved | max `Total Reserved` |
| Fragmentation | max `(reserved − allocated) ÷ reserved × 100` |
| Kernel total | sum of kernel durations; `pct_gpu_time` = total ÷ GPU union-busy × 100 |
| HtoD / DtoH / DtoD | `gpu_memcpy` durations grouped by direction |
| Sync time | `cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEventSynchronize`, blocking `cudaMemcpy`, etc. |

`user_annotation` events are excluded from CPU busy so DataLoader markers correctly
show up as bubbles.

---

## Bottleneck advisor rules

| id | trigger | severity |
| -- | ------- | -------- |
| `dataloader_stall` | DataLoader time > 5% of steps or one event > max(10 ms, 2× median step) | warning / critical |
| `h2d_sync_overhead` | sync + HtoD > 3% of steps and > 5 ms | warning / critical |
| `vram_fragmentation` | fragmentation > 20% or snapshot spike > 10 pp | warning / critical |
| `gpu_idle_bubble` | CPU idle bubble > 15% | warning / critical |
| `kernel_hotspot` | top kernel > 30% of GPU busy time | warning / critical |
| `step_time_jitter` | p99 / median > 2× | warning |
| `low_gpu_utilisation` | GPU active < 30% (informational) | info |
| `trace_parse_errors` | malformed events skipped | warning |
| `missing_profiler_steps` | no `ProfilerStep` annotations | info |

Thresholds are configurable via `AdvisorConfig`; findings are sorted by severity,
category, id and title.

---

## Project layout

```text
.
├── gpu_profiler/
│   ├── trace_parser.py     # streaming ijson / fallback parser
│   ├── analyzer.py         # numpy interval + pandas-friendly aggregates
│   ├── advisor.py          # deterministic bottleneck rules
│   ├── diff.py             # baseline/candidate deltas + kernel ranking
│   ├── gate.py             # CI pass/fail
│   ├── aggregate.py        # median multi-run aggregation
│   ├── reporting.py        # JUnit / Markdown / HTML / CSV / GitHub annotations
│   ├── manifest.py         # SHA-256 / environment provenance manifests
│   ├── store.py            # SQLite trace summary store
│   ├── config.py           # JSON config loading
│   ├── taxonomy.py         # kernel family grouping
│   ├── logging.py          # structured JSON logging
│   ├── collector.py        # pynvml live sampling
│   ├── sample.py           # real torch trace + synthetic trace generators
│   ├── api.py              # FastAPI app
│   ├── cli.py              # gpu-prof
│   └── models.py           # Pydantic schemas
├── tests/                  # parser, analyzer, diff, gate, CLI, API, collector, reports
├── benchmarks/             # large-trace benchmark harness + results
├── scripts/collect_gpu.py
├── examples/generate_trace.py
├── frontend/               # Next.js + Tailwind + Recharts + Framer Motion
├── .github/workflows/ci.yml
├── pyproject.toml
└── Dockerfile / docker-compose.yml
```

---

## Testing

```bash
python -m pytest -q
ruff check .
cd frontend && npm run typecheck && npm run build
```

The suite covers streaming parse (including gzip, bare arrays, malformed input,
20k events), exact metric math, advisor thresholds, diff/gate exit codes, CLI
subprocess behaviour, API upload/diff/check/404/413, NVML collection with a
fake driver, kernel normalisation/fuzzy matching, and all report exporters.

Benchmark:

```bash
PYTHONPATH=. python benchmarks/benchmark.py --sizes 10,25,50 --iterations 3
```

Latest results: 10 MB trace parses in ~0.91 s, 25 MB in ~2.3 s, 50 MB in
~4.5 s, and a 200 MB / 1.24 M-event stress trace in ~18.6 s with ~189 MB RSS.
Details in [benchmarks/results.md](benchmarks/results.md).

---

## Docker

```bash
docker compose up --build
# API:  http://localhost:8000/docs
# Web:  http://localhost:3000
```

For live NVML, run the API container with `--gpus all` (or use the compose
`gpus: all` override on a host with the NVIDIA container toolkit).

---

## Security & operational notes

- Uploads are size-limited and streamed; temp files are deleted after parsing.
- The API never accepts arbitrary filesystem paths — only uploaded ids.
- CORS is restricted by `GPU_PROF_CORS_ORIGINS`; set it explicitly in production.
- The in-memory trace store is bounded and TTL-expired; restarts lose summaries.
- The gate is deterministic but not a substitute for a full benchmark; use repeated
  runs and a warmup budget for noisy hardware.
- `pynvml` is optional and imported lazily; no driver is required for trace analysis.

---

## Kubernetes & SBOM

A Helm chart is provided at `deploy/helm/gpu-prof`:

```bash
helm upgrade --install gpu-prof deploy/helm/gpu-prof \
  --set image.tag=1.0.0 \
  --set apiKey=change-me
```

Generate a CycloneDX-like dependency SBOM:

```bash
python scripts/generate_sbom.py   # writes sbom.json
```

---

## License

MIT — see [LICENSE](LICENSE).