// @vitest-environment node
/**
 * Bus/audit event contract verification against the REAL committed fixture
 * bundles (tests/fixtures/gate-bundles) and the recorder's manifest emission
 * (release/compatibility.json says: emits v3, supports read [2, 3]).
 *
 * Guards against silent field-name drift between the Python emitters
 * (audiobus mic/playout/recorder, trial-worker session/worker) and what the
 * web player parses in lib/timeline.ts — drift here misplaces playback
 * without any error surfacing.
 */

import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { buildTimeline, parseJsonl, type BusEvent, type TrialManifest } from './timeline'

const GATE_BUNDLES_DIR = join(
  fileURLToPath(new URL('.', import.meta.url)),
  '..',
  '..',
  '..',
  'tests',
  'fixtures',
  'gate-bundles',
)

const bundles = existsSync(GATE_BUNDLES_DIR)
  ? readdirSync(GATE_BUNDLES_DIR).filter((d) =>
      existsSync(join(GATE_BUNDLES_DIR, d, 'bus_events.jsonl')),
    )
  : []

function readJsonl(bundle: string, file: string): BusEvent[] {
  const p = join(GATE_BUNDLES_DIR, bundle, file)
  return existsSync(p) ? parseJsonl(readFileSync(p, 'utf-8')) : []
}

function readManifest(bundle: string): TrialManifest | null {
  const p = join(GATE_BUNDLES_DIR, bundle, 'manifest.json')
  return existsSync(p) ? (JSON.parse(readFileSync(p, 'utf-8')) as TrialManifest) : null
}

const describeBundles = bundles.length > 0 ? describe : describe.skip

describeBundles('gate-bundle fixtures — event field contract for the player', () => {
  it('found at least the four committed gate bundles', () => {
    expect(bundles.length).toBeGreaterThanOrEqual(4)
  })

  for (const bundle of bundles) {
    describe(bundle, () => {
      const bus = readJsonl(bundle, 'bus_events.jsonl')
      const audit = readJsonl(bundle, 'audit_log.jsonl')
      const manifest = readManifest(bundle)

      it('every event carries numeric timestamp_ms and string type', () => {
        for (const e of [...bus, ...audit]) {
          expect(typeof e.timestamp_ms, JSON.stringify(e).slice(0, 120)).toBe('number')
          expect(Number.isFinite(e.timestamp_ms)).toBe(true)
          expect(typeof e.type).toBe('string')
        }
      })

      it('user_speech_start/end carry the fields the segment builder reads', () => {
        for (const e of bus) {
          if (e.type === 'user_speech_start') {
            // mic.py stamps turn_index (via _Utterance.extra) and either
            // duration_ms (bytes path) or streamed: true (stream path).
            expect(
              typeof e.duration_ms === 'number' || e.streamed === true,
              `user_speech_start without duration_ms or streamed in ${bundle}`,
            ).toBe(true)
          }
          if (e.type === 'user_speech_end') {
            expect(typeof e.sent_ms, 'user_speech_end.sent_ms').toBe('number')
            expect(typeof e.cancelled, 'user_speech_end.cancelled').toBe('boolean')
          }
        }
      })

      it('agent_speech_end carries duration_ms and starved_ms', () => {
        for (const e of bus) {
          if (e.type !== 'agent_speech_end') continue
          expect(typeof e.duration_ms).toBe('number')
          expect(typeof e.starved_ms).toBe('number')
        }
      })

      it('user_speech intent rows carry turn + text (transcript script source)', () => {
        for (const e of bus) {
          if (e.type !== 'user_speech') continue
          expect(typeof e.turn).toBe('number')
          expect(typeof e.text).toBe('string')
        }
      })

      it('buildTimeline consumes the bundle without producing impossible geometry', () => {
        const model = buildTimeline(manifest, bus, audit)
        expect(model.durationMs).toBeGreaterThan(0)
        // Every user/agent segment must be non-negative and inside the timeline.
        for (const s of [...model.userSegments, ...model.agentSegments]) {
          expect(s.busEndMs).toBeGreaterThanOrEqual(s.busStartMs)
          expect(s.busStartMs).toBeGreaterThanOrEqual(0)
        }
        // A serial playout queue cannot overlap itself.
        for (let i = 0; i + 1 < model.agentSegments.length; i++) {
          expect(model.agentSegments[i]!.busEndMs).toBeLessThanOrEqual(
            model.agentSegments[i + 1]!.busStartMs + 1e-6,
          )
        }
      })

      it('all interruption markers in these legacy audit logs classify as model_yield', () => {
        // Fixture audit logs contain Live API 'interrupted' notices with NO
        // paired bus cut and no cause field: they must render as model_yield
        // (never as caller barge-ins — realism finding #2).
        const model = buildTimeline(manifest, bus, audit)
        const auditNoticeCount = audit.filter((e) => e.type === 'interrupted').length
        const busCutCount = bus.filter((e) => e.type === 'interrupted').length
        if (busCutCount === 0) {
          expect(model.interruptions).toHaveLength(auditNoticeCount)
          expect(model.interruptions.every((m) => m.kind === 'model_yield')).toBe(true)
          expect(model.interruptions.every((m) => m.segmentIndex === null)).toBe(true)
        }
      })
    })
  }
})


// ---------------------------------------------------------------------------
// REAL v3 manifest (artifacts/smoke_audio_test) — per-channel origin shape
// ---------------------------------------------------------------------------

const SMOKE_MANIFEST_PATH = join(
  fileURLToPath(new URL('.', import.meta.url)),
  '..',
  '..',
  '..',
  'artifacts',
  'smoke_audio_test',
  'manifest.json',
)

const describeSmoke = existsSync(SMOKE_MANIFEST_PATH) ? describe : describe.skip

describeSmoke('real v3 manifest — smoke_audio_test bundle', () => {
  const manifest = JSON.parse(readFileSync(SMOKE_MANIFEST_PATH, 'utf-8')) as TrialManifest

  it('is the recorder-emitted v3 shape: per-channel timeline_origin_ms, no top-level origin', () => {
    expect(manifest.format_version).toBe(3)
    // The origin lives ON THE CHANNEL (recorder.py writes it per channel),
    // never at the manifest top level.
    expect(manifest.channels.user.timeline_origin_ms).toBe(0)
    expect((manifest as unknown as Record<string, unknown>).timeline_origin_ms).toBeUndefined()
    // v3 carries the extra downlink-scene channels alongside user/agent.
    const channelKeys = Object.keys(manifest.channels as Record<string, unknown>)
    expect(channelKeys).toEqual(
      expect.arrayContaining(['user', 'agent', 'agent_heard', 'user_dry', 'conversation']),
    )
  })

  it('buildTimeline reads the per-channel origin — and keeps origin 0 as a REAL origin', () => {
    const model = buildTimeline(manifest, [], [])
    expect(model.formatVersion).toBe(3)
    // CRITICAL: timeline_origin_ms is 0.0 here (falsy). It must survive as 0,
    // NOT collapse to null — null would demote this exact v3 bundle to the
    // legacy 4-tier heuristic path and disable the mix/origin playback math.
    expect(model.timelineOriginMs).toBe(0)
    expect(model.timelineOriginMs).not.toBeNull()
    // v2+ gating used by TrialDrilldown/Transport keys off formatVersion >= 2.
    expect((model.formatVersion ?? 0) >= 2).toBe(true)
    expect(model.durationMs).toBe(manifest.bus_time_ms_at_close)
  })
})

// ---------------------------------------------------------------------------
// Recorder manifest contract (release/compatibility.json: emits 3, reads [2,3])
// ---------------------------------------------------------------------------

const COMPAT_PATH = join(
  fileURLToPath(new URL('.', import.meta.url)),
  '..',
  '..',
  '..',
  'release',
  'compatibility.json',
)

const describeCompat = existsSync(COMPAT_PATH) ? describe : describe.skip

describeCompat('release/compatibility.json ↔ web loader manifest handling', () => {
  const compat = JSON.parse(readFileSync(COMPAT_PATH, 'utf-8')) as {
    artifact_manifest: { emits: number; supported_read_versions: number[] }
  }

  it('the web timeline mapper accepts every supported read version', () => {
    for (const v of compat.artifact_manifest.supported_read_versions) {
      const manifest: TrialManifest = {
        format_version: v,
        channels: {
          user: {
            filename: 'user.wav',
            sample_rate: 16000,
            duration_ms: 1000,
            markers: [],
            timeline_origin_ms: 250,
          },
          agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 1000, markers: [] },
        },
        events: { filename: 'bus_events.jsonl', count: 0 },
        bus_time_ms_at_close: 1500,
      }
      const model = buildTimeline(manifest, [], [])
      expect(model.formatVersion).toBe(v)
      // v2+ semantics (origin honored, mix preferred) key off formatVersion >= 2.
      expect((model.formatVersion ?? 0) >= 2).toBe(true)
      expect(model.timelineOriginMs).toBe(250)
    }
  })

  it('the recorder emit version is within the supported read range', () => {
    expect(compat.artifact_manifest.supported_read_versions).toContain(
      compat.artifact_manifest.emits,
    )
  })
})
