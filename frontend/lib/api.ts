import type {
  DiffResult,
  GpuCollectionResponse,
  HealthResponse,
  TraceSummary,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 180_000);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: init?.signal ?? controller.signal,
      headers: {
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...init?.headers,
      },
    });
    const text = await response.text();
    const payload = text ? JSON.parse(text) : null;
    if (!response.ok) {
      const detail =
        (payload && (payload.detail || payload.message)) ||
        `request failed with status ${response.status}`;
      throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), response.status);
    }
    return payload as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError("request timed out", 408);
    }
    throw new ApiError(error instanceof Error ? error.message : "network error", 0);
  } finally {
    clearTimeout(timeout);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export async function uploadTrace(
  file: File,
  includeTimeline = true,
): Promise<TraceSummary> {
  const form = new FormData();
  form.append("file", file);
  form.append("include_timeline", String(includeTimeline));
  return request<TraceSummary>("/api/traces", { method: "POST", body: form });
}

export interface GateThresholds {
  maxLatencyIncreasePct: number;
  maxVramIncreasePct: number;
  maxKernelRegressionPct: number;
}

export async function diffTraces(
  baselineId: string,
  candidateId: string,
  thresholds: GateThresholds,
): Promise<DiffResult> {
  return request<DiffResult>("/api/diff", {
    method: "POST",
    body: JSON.stringify({
      baseline_id: baselineId,
      candidate_id: candidateId,
      max_latency_increase_pct: thresholds.maxLatencyIncreasePct,
      max_vram_increase_pct: thresholds.maxVramIncreasePct,
      max_kernel_regression_pct: thresholds.maxKernelRegressionPct,
    }),
  });
}

export async function fetchGpu(): Promise<GpuCollectionResponse> {
  return request<GpuCollectionResponse>("/api/gpu");
}

export async function listTraces(): Promise<TraceSummary[]> {
  return request<TraceSummary[]>("/api/traces");
}

export { API_BASE };