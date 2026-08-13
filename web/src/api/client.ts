/** Thin fetch wrapper. All calls go through /api (Vite dev proxy → FastAPI). */

import type {
  GenerateScenariosRequest,
  GenerationJobStatus,
  GenerationKickoffResponse,
} from './types'

export const API_BASE = '/api'

export class ApiError extends Error {
  readonly status: number
  readonly detail: string

  constructor(status: number, detail: string) {
    super(`API ${status}: ${detail}`)
    this.status = status
    this.detail = detail
  }
}

async function parseError(res: Response): Promise<never> {
  let detail = res.statusText
  try {
    const body = (await res.json()) as { detail?: unknown }
    if (body.detail)
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
  } catch {
    /* non-JSON error body */
  }
  throw new ApiError(res.status, detail)
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`)
  if (!res.ok) await parseError(res)
  return (await res.json()) as T
}

export async function apiSend<T>(
  path: string,
  method: 'POST' | 'PUT' | 'DELETE',
  body?: unknown,
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) await parseError(res)
  return (await res.json()) as T
}

/** WS URL for /monitor/{run_id}, routed through the same /api proxy. */
export function monitorSocketUrl(runId: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${API_BASE}/monitor/${encodeURIComponent(runId)}`
}

/** Kick off scenario generation (POST /scenarios/generate). */
export function generateScenarios(
  body: GenerateScenariosRequest,
): Promise<GenerationKickoffResponse> {
  return apiSend<GenerationKickoffResponse>('/scenarios/generate', 'POST', body)
}

/** Poll one generation job (GET /scenarios/generate/{job_id}). */
export function getGenerationJob(jobId: string): Promise<GenerationJobStatus> {
  return apiGet<GenerationJobStatus>(`/scenarios/generate/${encodeURIComponent(jobId)}`)
}

/** List recent generation jobs, newest first (GET /scenarios/generate?limit=…). */
export function listGenerationJobs(limit = 20): Promise<GenerationJobStatus[]> {
  return apiGet<GenerationJobStatus[]>(`/scenarios/generate?limit=${limit}`)
}
