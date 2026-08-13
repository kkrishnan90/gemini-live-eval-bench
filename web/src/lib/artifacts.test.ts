import { describe, expect, it } from 'vitest'
import { fixtureBundle, isPlayable, resolveArtifactUrl, resolveBundle } from './artifacts'

describe('artifact link resolution (10.8)', () => {
  it('passes http(s) links (fake-gcs / signed V4) through untouched', () => {
    expect(resolveArtifactUrl('http://localhost:4443/download/bucket/o/user.wav')).toBe(
      'http://localhost:4443/download/bucket/o/user.wav',
    )
    expect(resolveArtifactUrl('https://storage.googleapis.com/b/user.wav?sig=x')).toBe(
      'https://storage.googleapis.com/b/user.wav?sig=x',
    )
  })

  it('maps none-local repo paths onto the dev-server /artifacts mount', () => {
    expect(resolveArtifactUrl('artifacts/live-trial-5/user.wav')).toBe(
      '/artifacts/live-trial-5/user.wav',
    )
    expect(resolveArtifactUrl('./artifacts/live-trial-5/agent.wav')).toBe(
      '/artifacts/live-trial-5/agent.wav',
    )
    expect(resolveArtifactUrl('live-trial-5/bus_events.jsonl')).toBe(
      '/artifacts/live-trial-5/bus_events.jsonl',
    )
  })

  it('leaves gs:// links intact and marks them unplayable', () => {
    const gs = 'gs://bucket/trials/t1/agent.wav'
    expect(resolveArtifactUrl(gs)).toBe(gs)
    expect(isPlayable(gs)).toBe(false)
    expect(isPlayable('/artifacts/live-trial-5/user.wav')).toBe(true)
  })

  it('resolves a full API links payload into a bundle', () => {
    const bundle = resolveBundle({
      user_wav: 'artifacts/live-trial-5/user.wav',
      agent_wav: 'artifacts/live-trial-5/agent.wav',
      bus_events: 'artifacts/live-trial-5/bus_events.jsonl',
      audit_log: 'artifacts/live-trial-5/audit_log.jsonl',
      manifest: 'artifacts/live-trial-5/manifest.json',
      completion: 'artifacts/live-trial-5/completion.json',
      final_db: 'artifacts/live-trial-5/final_db.json',
    })
    expect(bundle.userWav).toBe('/artifacts/live-trial-5/user.wav')
    expect(bundle.manifest).toBe('/artifacts/live-trial-5/manifest.json')
    expect(bundle.completion).toBe('/artifacts/live-trial-5/completion.json')
  })

  it('resolves a trial_result link from the API into bundle.trialResult', () => {
    const bundle = resolveBundle({
      manifest: 'artifacts/t5/manifest.json',
      completion: 'http://fake-gcs/bucket/completion.json?alt=media',
      trial_result: 'http://fake-gcs/bucket/trial_result.json',
    })
    expect(bundle.completion).toBe('http://fake-gcs/bucket/completion.json?alt=media')
    expect(bundle.trialResult).toBe('http://fake-gcs/bucket/trial_result.json')
  })

  it('missing links resolve to null, not broken URLs', () => {
    const bundle = resolveBundle({ user_wav: 'artifacts/t/user.wav' })
    expect(bundle.userWav).toBe('/artifacts/t/user.wav')
    expect(bundle.agentWav).toBeNull()
    expect(bundle.manifest).toBeNull()
    expect(bundle.trialResult).toBeNull()
  })

  it('fixture mode builds the whole bundle from a name', () => {
    const bundle = fixtureBundle('live-pert-combined')
    expect(bundle.userWav).toBe('/artifacts/live-pert-combined/user.wav')
    expect(bundle.busEvents).toBe('/artifacts/live-pert-combined/bus_events.jsonl')
    expect(bundle.trialResult).toBe('/artifacts/live-pert-combined/trial_result.json')
  })
})
