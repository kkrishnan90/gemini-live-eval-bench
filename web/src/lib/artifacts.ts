/**
 * Artifact link resolution (task 10.8): the API's /trials/{id}/artifacts
 * returns links whose shape depends on the configured StorageLinker:
 *   - "none-local": repo-relative file paths (artifacts/<trial>/user.wav)
 *   - "fake-gcs":   absolute http(s) media URLs
 *   - "gcs-v4":     signed https URLs (Phase 12)
 * The SPA can fetch http(s) links directly; local paths are reachable via
 * the dev server's /artifacts fixture mount (vite.config.ts).
 */
import type { ArtifactLinksResponse } from '../api/types'

export function resolveArtifactUrl(link: string): string {
  if (/^https?:\/\//.test(link)) return link
  // gs:// can't be fetched from a browser; surface it untouched so the UI
  // can show the path with a copy affordance instead of a broken player.
  if (link.startsWith('gs://')) return link
  const path = link.replace(/^\.?\//, '')
  if (path.startsWith('artifacts/')) return `/${path}`
  return `/artifacts/${path}`
}

export function isPlayable(link: string): boolean {
  return !link.startsWith('gs://')
}

export interface ResolvedBundle {
  userWav: string | null
  agentWav: string | null
  conversationWav: string | null
  busEvents: string | null
  auditLog: string | null
  manifest: string | null
  completion: string | null
  trialResult: string | null
  finalDb: string | null
}

const KEYS: Record<keyof ResolvedBundle, string[]> = {
  userWav: ['user_wav'],
  agentWav: ['agent_wav'],
  conversationWav: ['conversation_wav'],
  busEvents: ['bus_events'],
  auditLog: ['audit_log'],
  manifest: ['manifest'],
  completion: ['completion'],
  trialResult: ['trial_result'],
  finalDb: ['final_db'],
}

export function resolveBundle(links: ArtifactLinksResponse['links']): ResolvedBundle {
  const out = {} as ResolvedBundle
  for (const key of Object.keys(KEYS) as (keyof ResolvedBundle)[]) {
    const wire = KEYS[key].find((k) => links[k])
    out[key] = wire && links[wire] ? resolveArtifactUrl(links[wire]) : null
  }
  return out
}

/** Fixture-mode bundle for /trials/fixture/:name (dev demo without the stack). */
export function fixtureBundle(name: string): ResolvedBundle {
  const base = `/artifacts/${encodeURIComponent(name)}`
  return {
    userWav: `${base}/user.wav`,
    agentWav: `${base}/agent.wav`,
    conversationWav: `${base}/conversation.wav`,
    busEvents: `${base}/bus_events.jsonl`,
    auditLog: `${base}/audit_log.jsonl`,
    manifest: `${base}/manifest.json`,
    completion: `${base}/completion.json`,
    trialResult: `${base}/trial_result.json`,
    finalDb: `${base}/final_db.json`,
  }
}
