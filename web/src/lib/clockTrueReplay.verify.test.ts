// @vitest-environment node
/**
 * Clock-true-replay verification against real legacy fixture bundles.
 * Reads WAV data, manifest.json, and bus_events.jsonl directly from the
 * artifacts directory — no WebAudio API, no network.
 *
 * Three fixtures tested:
 *  - probe-trial     : pure-concat vintage (user.wav duration == Σ sent_ms exactly)
 *  - live-trial-5    : anchored vintage (~2.3 s drift over 105 s)
 *  - live-pert-combined : heaviest noise bed, ~17.1 s drift over 145 s
 */

import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  agentSlices,
  clampSlicesToNextStart,
  computeUserSlicesWithTier,
  type UserAlignmentTier,
  type WavSlice,
} from './align'
import { buildTimeline, parseJsonl, type BusEvent, type TrialManifest } from './timeline'

// ---------------------------------------------------------------------------
// Path helpers

const ARTIFACTS_DIR = join(
  fileURLToPath(new URL('.', import.meta.url)),
  '..',
  '..',
  '..',
  'artifacts',
)

function fixturePath(bundle: string, file: string): string {
  return join(ARTIFACTS_DIR, bundle, file)
}

const LEGACY_BUNDLES = ['probe-trial', 'live-trial-5', 'live-pert-combined'] as const
const legacyFixturesPresent = LEGACY_BUNDLES.every((bundle) =>
  existsSync(fixturePath(bundle, 'manifest.json')),
)

function readManifest(bundle: string): TrialManifest {
  return JSON.parse(readFileSync(fixturePath(bundle, 'manifest.json'), 'utf-8')) as TrialManifest
}

function readBusEvents(bundle: string): BusEvent[] {
  return parseJsonl(readFileSync(fixturePath(bundle, 'bus_events.jsonl'), 'utf-8'))
}

// ---------------------------------------------------------------------------
// Inline WAV parser — 16-bit signed PCM → Float32Array.
// Walks RIFF chunks to find fmt/data without assuming a fixed 44-byte header.

function parseWav16(buf: Buffer): { samples: Float32Array; sampleRate: number } {
  if (
    buf.subarray(0, 4).toString('ascii') !== 'RIFF' ||
    buf.subarray(8, 12).toString('ascii') !== 'WAVE'
  ) {
    throw new Error('Not a RIFF/WAVE file')
  }

  let sampleRate = 0
  let bitsPerSample = 16
  let numChannels = 1
  let dataOffset = -1
  let dataSize = 0

  let pos = 12
  while (pos + 8 <= buf.length) {
    const id = buf.subarray(pos, pos + 4).toString('ascii')
    const chunkSize = buf.readUInt32LE(pos + 4)
    if (id === 'fmt ') {
      // fmt chunk data layout (offsets relative to chunk data start at pos+8):
      //   +0  audio format  (uint16, 1 = PCM)
      //   +2  num channels  (uint16)
      //   +4  sample rate   (uint32)
      //   +8  byte rate     (uint32)
      //  +12  block align   (uint16)
      //  +14  bits/sample   (uint16)
      numChannels = buf.readUInt16LE(pos + 10) // pos + 8 + 2
      sampleRate = buf.readUInt32LE(pos + 12) // pos + 8 + 4
      bitsPerSample = buf.readUInt16LE(pos + 22) // pos + 8 + 14
    } else if (id === 'data') {
      dataOffset = pos + 8
      dataSize = chunkSize
      break
    }
    pos += 8 + chunkSize + (chunkSize % 2) // word-align between chunks
  }

  if (dataOffset < 0 || sampleRate === 0) {
    throw new Error('Malformed WAV: missing fmt or data chunk')
  }

  const bytesPerSample = bitsPerSample >> 3
  const frameSize = bytesPerSample * numChannels
  const numFrames = Math.floor(dataSize / frameSize)
  const samples = new Float32Array(numFrames)

  for (let i = 0; i < numFrames; i++) {
    // Read only the first channel for mono/stereo WAVs.
    const raw = buf.readInt16LE(dataOffset + i * frameSize)
    samples[i] = raw / 32768.0
  }

  return { samples, sampleRate }
}

function readUserWav(bundle: string): { samples: Float32Array; sampleRate: number } {
  return parseWav16(readFileSync(fixturePath(bundle, 'user.wav')))
}

// ---------------------------------------------------------------------------
// Assertion helpers

/** True iff no slice's end exceeds the next slice's bus start (no overlap). */
function noOverlap(slices: WavSlice[]): boolean {
  for (let i = 0; i + 1 < slices.length; i++) {
    const s = slices[i]!
    const next = slices[i + 1]!
    if (s.busStartMs + s.durationMs > next.busStartMs + 1e-9) return false
  }
  return true
}

/** busStartMs values are strictly increasing (required for 'anchored' slices). */
function strictlyIncreasing(slices: WavSlice[]): boolean {
  for (let i = 1; i < slices.length; i++) {
    if ((slices[i]?.busStartMs ?? -Infinity) <= (slices[i - 1]?.busStartMs ?? Infinity)) return false
  }
  return true
}

// ---------------------------------------------------------------------------
// Tests

// These are verification fixtures captured from production, not source-tree
// unit-test assets. A clean checkout (and the clean-slate deployment flow)
// intentionally has no artifacts/ directory, so skip this fixture suite
// rather than turning missing external evidence into a product test failure.
const describeLegacyFixtures = legacyFixturesPresent ? describe : describe.skip

describeLegacyFixtures('clock-true-replay: real legacy fixture bundles', () => {
  // -------------------------------------------------------------------------
  describe('probe-trial — pure-concat vintage', () => {
    it('user tier is "concat"; wavStartMs values are cumulative sent_ms', () => {
      const manifest = readManifest('probe-trial')
      const busEvents = readBusEvents('probe-trial')
      const { samples, sampleRate } = readUserWav('probe-trial')
      const model = buildTimeline(manifest, busEvents, [])

      const { slices, tier } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )

      expect(tier).toBe('concat' as UserAlignmentTier)
      expect(slices).toHaveLength(2)

      const sortedSegs = [...model.userSegments].sort((a, b) => a.busStartMs - b.busStartMs)

      // Turn 1: wavStartMs = 0 (start of WAV), busStartMs = speech-start timestamp.
      expect(slices[0]).toMatchObject({
        wavStartMs: 0,
        busStartMs: sortedSegs[0]!.busStartMs,
      })

      // Turn 2: wavStartMs = sent_ms of turn 1 (3731 ms cumulative).
      const sentMs1 = sortedSegs[0]!.busEndMs - sortedSegs[0]!.busStartMs
      expect(slices[1]).toMatchObject({
        wavStartMs: sentMs1,
        busStartMs: sortedSegs[1]!.busStartMs,
      })
    })

    it('agent lane: no agent segments (probe-trial has no agent speech)', () => {
      const manifest = readManifest('probe-trial')
      const busEvents = readBusEvents('probe-trial')
      const model = buildTimeline(manifest, busEvents, [])
      expect(agentSlices(model)).toHaveLength(0)
    })

    it('clampSlicesToNextStart: no overlaps; last end ≤ bus_time_ms_at_close', () => {
      const manifest = readManifest('probe-trial')
      const busEvents = readBusEvents('probe-trial')
      const { samples, sampleRate } = readUserWav('probe-trial')
      const model = buildTimeline(manifest, busEvents, [])

      const { slices } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )
      const clamped = clampSlicesToNextStart(slices)

      expect(noOverlap(clamped)).toBe(true)

      const last = clamped[clamped.length - 1]
      if (last) {
        // 1 ms tolerance for floating-point accumulation.
        expect(last.busStartMs + last.durationMs).toBeLessThanOrEqual(
          manifest.bus_time_ms_at_close + 1,
        )
      }
    })
  })

  // -------------------------------------------------------------------------
  describe('live-trial-5 — anchored vintage (~2.3 s drift over 105 s)', () => {
    it('user tier is "anchored" or better (origin/concat also acceptable)', () => {
      const manifest = readManifest('live-trial-5')
      const busEvents = readBusEvents('live-trial-5')
      const { samples, sampleRate } = readUserWav('live-trial-5')
      const model = buildTimeline(manifest, busEvents, [])

      const { tier } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )

      const acceptable: UserAlignmentTier[] = ['origin', 'concat', 'anchored']
      expect(acceptable).toContain(tier)
    })

    it('agent slices: busStartMs equals agent_speech_start timestamp exactly', () => {
      const manifest = readManifest('live-trial-5')
      const busEvents = readBusEvents('live-trial-5')
      const model = buildTimeline(manifest, busEvents, [])

      const startTimestamps = busEvents
        .filter((e) => e.type === 'agent_speech_start')
        .sort((a, b) => a.timestamp_ms - b.timestamp_ms)
        .map((e) => e.timestamp_ms)

      const slices = agentSlices(model)
      expect(slices).toHaveLength(startTimestamps.length)

      for (let i = 0; i < slices.length; i++) {
        // busStartMs is assigned directly from e.timestamp_ms in buildTimeline —
        // should be bitwise identical, not just approximately equal.
        expect(slices[i]!.busStartMs).toBe(startTimestamps[i])
      }
    })

    it('agent slices: Σ durations == manifest agent duration_ms within 1 ms', () => {
      const manifest = readManifest('live-trial-5')
      const busEvents = readBusEvents('live-trial-5')
      const model = buildTimeline(manifest, busEvents, [])

      const total = agentSlices(model).reduce((s, sl) => s + sl.durationMs, 0)
      expect(Math.abs(total - manifest.channels.agent.duration_ms)).toBeLessThan(1)
    })

    it('clampSlicesToNextStart: no overlaps; last end ≤ bus_time_ms_at_close', () => {
      const manifest = readManifest('live-trial-5')
      const busEvents = readBusEvents('live-trial-5')
      const { samples, sampleRate } = readUserWav('live-trial-5')
      const model = buildTimeline(manifest, busEvents, [])

      const { slices: userSl } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )
      const clampedUser = clampSlicesToNextStart(userSl)
      const clampedAgent = clampSlicesToNextStart(agentSlices(model))

      expect(noOverlap(clampedUser)).toBe(true)
      expect(noOverlap(clampedAgent)).toBe(true)

      const lastUser = clampedUser[clampedUser.length - 1]
      if (lastUser) {
        expect(lastUser.busStartMs + lastUser.durationMs).toBeLessThanOrEqual(
          manifest.bus_time_ms_at_close + 1,
        )
      }
      const lastAgent = clampedAgent[clampedAgent.length - 1]
      if (lastAgent) {
        expect(lastAgent.busStartMs + lastAgent.durationMs).toBeLessThanOrEqual(
          manifest.bus_time_ms_at_close + 1,
        )
      }
    })
  })

  // -------------------------------------------------------------------------
  describe('live-pert-combined — heaviest noise bed, ~17.1 s drift', () => {
    it('user tier is one of the four valid values; if "anchored", slices strictly increase', () => {
      const manifest = readManifest('live-pert-combined')
      const busEvents = readBusEvents('live-pert-combined')
      const { samples, sampleRate } = readUserWav('live-pert-combined')
      const model = buildTimeline(manifest, busEvents, [])

      // Must not crash on the hardest bundle.
      const { slices, tier } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )

      const validTiers: UserAlignmentTier[] = ['origin', 'concat', 'anchored', 'unaligned']
      expect(validTiers).toContain(tier)

      if (tier === 'anchored') {
        // Anchors must produce strictly increasing busStartMs values —
        // non-monotone anchors indicate a detection failure that should have
        // fallen back to 'unaligned'.
        expect(slices.length).toBeGreaterThan(0)
        expect(strictlyIncreasing(slices)).toBe(true)
      }
    })

    it('agent slices: busStartMs equals agent_speech_start timestamp exactly', () => {
      const manifest = readManifest('live-pert-combined')
      const busEvents = readBusEvents('live-pert-combined')
      const model = buildTimeline(manifest, busEvents, [])

      const startTimestamps = busEvents
        .filter((e) => e.type === 'agent_speech_start')
        .sort((a, b) => a.timestamp_ms - b.timestamp_ms)
        .map((e) => e.timestamp_ms)

      const slices = agentSlices(model)
      expect(slices).toHaveLength(startTimestamps.length)

      for (let i = 0; i < slices.length; i++) {
        expect(slices[i]!.busStartMs).toBe(startTimestamps[i])
      }
    })

    it('agent slices: Σ durations == manifest agent duration_ms within 1 ms', () => {
      const manifest = readManifest('live-pert-combined')
      const busEvents = readBusEvents('live-pert-combined')
      const model = buildTimeline(manifest, busEvents, [])

      const total = agentSlices(model).reduce((s, sl) => s + sl.durationMs, 0)
      expect(Math.abs(total - manifest.channels.agent.duration_ms)).toBeLessThan(1)
    })

    it('clampSlicesToNextStart: no overlaps; last end ≤ bus_time_ms_at_close', () => {
      const manifest = readManifest('live-pert-combined')
      const busEvents = readBusEvents('live-pert-combined')
      const { samples, sampleRate } = readUserWav('live-pert-combined')
      const model = buildTimeline(manifest, busEvents, [])

      const { slices: userSl } = computeUserSlicesWithTier(
        samples,
        sampleRate,
        model.userSegments,
        model.durationMs,
        model.timelineOriginMs,
      )
      const clampedUser = clampSlicesToNextStart(userSl)
      const clampedAgent = clampSlicesToNextStart(agentSlices(model))

      expect(noOverlap(clampedUser)).toBe(true)
      expect(noOverlap(clampedAgent)).toBe(true)

      const lastUser = clampedUser[clampedUser.length - 1]
      if (lastUser) {
        expect(lastUser.busStartMs + lastUser.durationMs).toBeLessThanOrEqual(
          manifest.bus_time_ms_at_close + 1,
        )
      }
      const lastAgent = clampedAgent[clampedAgent.length - 1]
      if (lastAgent) {
        expect(lastAgent.busStartMs + lastAgent.durationMs).toBeLessThanOrEqual(
          manifest.bus_time_ms_at_close + 1,
        )
      }
    })
  })
})
