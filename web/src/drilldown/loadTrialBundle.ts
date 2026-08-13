import type { ResolvedBundle } from '../lib/artifacts'
import { parseJsonl, type BusEvent, type TrialManifest } from '../lib/timeline'

export interface CompletionReport {
  score: number
  hash_actual: string
  hash_expected: string
  diffs: { kind: string; path: string; expected?: unknown; actual?: unknown }[]
}

export interface TrialResultFile {
  trial_id: string
  end_reason: string
  task_completion: number
  usage?: { input_tokens: number; output_tokens: number; total_tokens: number } | null
  tool_validity?: {
    counts: Record<string, number>
    cancelled: number
    total: number
    valid_ratio: number
  } | null
  resumed?: boolean
}

export interface TrialBundleData {
  manifest: TrialManifest | null
  busEvents: BusEvent[]
  auditEvents: BusEvent[]
  completion: CompletionReport | null
  trialResult: TrialResultFile | null
}

async function fetchJson<T>(url: string | null): Promise<T | null> {
  if (!url) return null
  try {
    const res = await fetch(url)
    if (!res.ok) return null
    return (await res.json()) as T
  } catch {
    return null
  }
}

async function fetchJsonl(url: string | null): Promise<BusEvent[]> {
  if (!url) return []
  try {
    const res = await fetch(url)
    if (!res.ok) return []
    return parseJsonl(await res.text())
  } catch {
    return []
  }
}

export async function loadTrialBundle(bundle: ResolvedBundle): Promise<TrialBundleData> {
  // Prefer the direct trial_result link from the artifact resolver; fall back to
  // the URL-derivation only for fixture bundles built before the trialResult key
  // was added (API-mode URLs carry query strings that break the $-anchored regex).
  const trialResultUrl: string | null =
    bundle.trialResult ??
    (bundle.completion
      ? bundle.completion.replace(/completion\.json$/, 'trial_result.json')
      : null)

  const [manifest, busEvents, auditEvents, completion, trialResult] = await Promise.all([
    fetchJson<TrialManifest>(bundle.manifest),
    fetchJsonl(bundle.busEvents),
    fetchJsonl(bundle.auditLog),
    fetchJson<CompletionReport>(bundle.completion),
    fetchJson<TrialResultFile>(trialResultUrl),
  ])
  return { manifest, busEvents, auditEvents, completion, trialResult }
}

export async function decodeWav(
  url: string | null,
  ctx: AudioContext,
): Promise<AudioBuffer | null> {
  if (!url) return null
  try {
    const res = await fetch(url)
    if (!res.ok) return null
    return await ctx.decodeAudioData(await res.arrayBuffer())
  } catch {
    return null
  }
}
