import { describe, expect, it } from 'vitest'
import {
  buildUserSlices,
  clampSlicesToNextStart,
  computeUserSlices,
  computeUserSlicesWithTier,
  detectSpeechRuns,
  detectUserAnchors,
  frameEnergies,
  refineOnset,
  silenceRegions,
  speechTimeMs,
  type Anchor,
  type WavSlice,
} from './align'
import type { UserSegment } from './timeline'

const FRAME = 50

/** Build a frame-energy array from (startMs, endMs, level) spans over totalMs. */
function energies(totalMs: number, spans: [number, number, number][]): Float32Array {
  const out = new Float32Array(Math.floor(totalMs / FRAME))
  for (const [a, b, level] of spans) {
    for (let f = Math.floor(a / FRAME); f < Math.min(out.length, Math.floor(b / FRAME)); f++) {
      out[f] = level
    }
  }
  return out
}

function seg(turnIndex: number, busStartMs: number, busEndMs: number): UserSegment {
  return { turnIndex, busStartMs, busEndMs, cancelled: false }
}

describe('frameEnergies', () => {
  it('computes mean-abs per 50 ms frame', () => {
    const sr = 1000 // 50 samples per frame
    const samples = new Float32Array(150)
    samples.fill(0.5, 50, 100) // second frame loud
    const en = frameEnergies(samples, sr)
    expect(en.length).toBe(3)
    expect(en[0]).toBeCloseTo(0, 6)
    expect(en[1]).toBeCloseTo(0.5, 6)
    expect(en[2]).toBeCloseTo(0, 6)
  })
})

describe('detectSpeechRuns — adaptive threshold + run joining', () => {
  it('finds speech runs and ignores sub-800ms blips', () => {
    const en = energies(60_000, [
      [5_000, 15_000, 0.5], // turn 1
      [20_000, 20_200, 0.5], // blip: too short to be a run
      [30_000, 42_000, 0.5], // turn 2
    ])
    const runs = detectSpeechRuns(en)
    expect(runs).toEqual([
      { startMs: 5_000, endMs: 15_000 },
      { startMs: 30_000, endMs: 42_000 },
    ])
  })

  it('joins voiced stretches separated by sub-1.5s pauses into one run', () => {
    const en = energies(40_000, [
      [5_000, 10_000, 0.5],
      [11_000, 16_000, 0.5], // 1 s pause: same utterance
      [30_000, 35_000, 0.5], // 14 s pause: new run
    ])
    const runs = detectSpeechRuns(en)
    expect(runs).toEqual([
      { startMs: 5_000, endMs: 16_000 },
      { startMs: 30_000, endMs: 35_000 },
    ])
  })

  it('keeps a loud noise floor below threshold (perturbed recordings)', () => {
    const en = energies(60_000, [
      [0, 60_000, 0.02], // constant background noise
      [10_000, 20_000, 0.5], // actual speech
    ])
    const runs = detectSpeechRuns(en)
    expect(runs).toEqual([{ startMs: 10_000, endMs: 20_000 }])
  })
})

describe('refineOnset — energy-mass window snap', () => {
  it('snaps past a leading noise burst that merged into the run', () => {
    // Run = 2 s of quiet-ish noise followed by 4 s of loud speech; the known
    // speech duration is 4 s, so the window must land on the loud part.
    const en = energies(20_000, [
      [4_000, 6_000, 0.1], // merged noise burst
      [6_000, 10_000, 0.6], // real speech
    ])
    const onset = refineOnset(en, { startMs: 4_000, endMs: 10_000 }, 4_000)
    expect(onset).toBe(6_000)
  })

  it('returns the run start when the run is no longer than the speech', () => {
    const en = energies(10_000, [[2_000, 6_000, 0.5]])
    expect(refineOnset(en, { startMs: 2_000, endMs: 6_000 }, 5_000)).toBe(2_000)
  })
})

describe('detectUserAnchors', () => {
  it('anchors each user turn at its detected wav onset', () => {
    // WAV drifted 1 s (turn 1) and 3 s (turn 2) behind bus time.
    const en = energies(60_000, [
      [9_000, 19_000, 0.5],
      [37_000, 47_000, 0.5],
    ])
    const anchors = detectUserAnchors(en, [seg(1, 10_000, 20_000), seg(2, 40_000, 50_000)])
    expect(anchors).toEqual([
      { busMs: 10_000, wavMs: 9_000 },
      { busMs: 40_000, wavMs: 37_000 },
    ])
  })

  it('returns no anchors when run and turn counts disagree', () => {
    const en = energies(60_000, [[9_000, 19_000, 0.5]])
    expect(detectUserAnchors(en, [seg(1, 10_000, 20_000), seg(2, 40_000, 50_000)])).toEqual([])
  })
})

describe('buildUserSlices', () => {
  it('trusts timeline_origin_ms exactly when present (gap-filled recorders)', () => {
    expect(buildUserSlices(100_000, 105_000, 4_200, [{ busMs: 0, wavMs: 0 }])).toEqual([
      { busStartMs: 4_200, wavStartMs: 0, durationMs: 100_000 },
    ])
  })

  it('uses one identity slice when wav and bus durations already agree', () => {
    expect(buildUserSlices(100_100, 100_000, null, [{ busMs: 5_000, wavMs: 2_000 }])).toEqual([
      { busStartMs: 0, wavStartMs: 0, durationMs: 100_100 },
    ])
  })

  it('falls back to an identity slice without anchors', () => {
    expect(buildUserSlices(90_000, 100_000, null, [])).toEqual([
      { busStartMs: 0, wavStartMs: 0, durationMs: 90_000 },
    ])
  })

  it('pins each anchored turn at its bus start and parks lost time as silence', () => {
    const anchors: Anchor[] = [
      { busMs: 10_000, wavMs: 9_000 },
      { busMs: 40_000, wavMs: 37_000 },
    ]
    const slices = buildUserSlices(50_000, 60_000, null, anchors)
    expect(slices).toEqual([
      // lead-in audio ends exactly at the first anchor
      { busStartMs: 1_000, wavStartMs: 0, durationMs: 9_000 },
      // turn 1 + following audio: 28 s of wav for a 30 s bus interval
      { busStartMs: 10_000, wavStartMs: 9_000, durationMs: 28_000 },
      // tail: rest of the wav, ends before the bus timeline does (padding)
      { busStartMs: 40_000, wavStartMs: 37_000, durationMs: 13_000 },
    ])
  })

  it('clamps a slice that holds more audio than its bus interval', () => {
    const anchors: Anchor[] = [
      { busMs: 10_000, wavMs: 2_000 },
      { busMs: 15_000, wavMs: 9_000 }, // 7 s of wav but only 5 s of bus time
    ]
    const slices = buildUserSlices(20_000, 30_000, null, anchors)
    expect(slices[1]).toEqual({ busStartMs: 10_000, wavStartMs: 2_000, durationMs: 5_000 })
  })

  it('trims the lead-in when the first anchor sits earlier on the bus than in the wav', () => {
    const slices = buildUserSlices(30_000, 40_000, null, [{ busMs: 2_000, wavMs: 5_000 }])
    expect(slices[0]).toEqual({ busStartMs: 0, wavStartMs: 3_000, durationMs: 2_000 })
  })
})

describe('computeUserSlices — end to end on synthetic samples', () => {
  it('detects drift and produces bus-pinned slices', () => {
    const sr = 1000
    const samples = new Float32Array(50 * sr) // 50 s wav vs 60 s bus
    samples.fill(0.5, 9 * sr, 19 * sr)
    samples.fill(0.5, 37 * sr, 47 * sr)
    const slices = computeUserSlices(
      samples,
      sr,
      [seg(1, 10_000, 20_000), seg(2, 40_000, 50_000)],
      60_000,
      null,
    )
    expect(slices.map((s) => s.busStartMs)).toEqual([1_000, 10_000, 40_000])
    expect(slices.map((s) => s.wavStartMs)).toEqual([0, 9_000, 37_000])
  })

  it('short-circuits to the exact mapping when timeline_origin_ms exists', () => {
    const sr = 1000
    const samples = new Float32Array(10 * sr)
    expect(computeUserSlices(samples, sr, [seg(1, 500, 1_000)], 12_000, 1_500)).toEqual([
      { busStartMs: 1_500, wavStartMs: 0, durationMs: 10_000 },
    ])
  })
})

describe('computeUserSlicesWithTier — 4-tier priority chain', () => {
  it('tier origin: timeline_origin_ms present → single slice at that bus offset', () => {
    const sr = 1000
    const samples = new Float32Array(10 * sr) // 10 s WAV
    const { slices, tier } = computeUserSlicesWithTier(samples, sr, [seg(1, 500, 1_000)], 12_000, 1_500)
    expect(tier).toBe('origin')
    expect(slices).toEqual([{ busStartMs: 1_500, wavStartMs: 0, durationMs: 10_000 }])
  })

  it('tier concat: wav duration ≈ Σ sent_ms (probe-trial vintage) → per-turn slices', () => {
    const sr = 16_000
    const SENT_MS_1 = 3_731, SENT_MS_2 = 3_891
    // WAV contains exactly the speech bytes: 7622 ms total.
    const totalSamples = Math.round(((SENT_MS_1 + SENT_MS_2) / 1000) * sr)
    const samples = new Float32Array(totalSamples)
    const { slices, tier } = computeUserSlicesWithTier(
      samples,
      sr,
      [seg(1, 2_000, 2_000 + SENT_MS_1), seg(2, 8_000, 8_000 + SENT_MS_2)],
      20_000,
      null,
    )
    expect(tier).toBe('concat')
    expect(slices).toHaveLength(2)
    expect(slices[0]).toMatchObject({ busStartMs: 2_000, wavStartMs: 0, durationMs: SENT_MS_1 })
    expect(slices[1]).toMatchObject({
      busStartMs: 8_000,
      wavStartMs: SENT_MS_1,
      durationMs: SENT_MS_2,
    })
  })

  it('tier concat: mismatch > 100 ms falls through to the next tier (anchored)', () => {
    const sr = 1000
    // 50 s WAV vs Σ sent_ms = 20 s → 30 s mismatch → concat does NOT fire.
    const samples = new Float32Array(50 * sr)
    samples.fill(0.5, 9 * sr, 19 * sr)   // turn 1 speech
    samples.fill(0.5, 37 * sr, 47 * sr)  // turn 2 speech
    const { tier } = computeUserSlicesWithTier(
      samples,
      sr,
      [seg(1, 10_000, 20_000), seg(2, 40_000, 50_000)],
      60_000,
      null,
    )
    // Drift > 250 ms → not identity-if-close; energy runs found → 'anchored'.
    expect(tier).toBe('anchored')
  })

  it('tier unaligned: large drift, flat audio, no reliable energy → identity slice + unaligned', () => {
    const sr = 1000
    // All-zero samples: no speech detected, energy anchoring fails → unaligned.
    const samples = new Float32Array(50 * sr)
    const { slices, tier } = computeUserSlicesWithTier(
      samples,
      sr,
      [seg(1, 10_000, 20_000), seg(2, 40_000, 50_000)],
      60_000,
      null,
    )
    expect(tier).toBe('unaligned')
    expect(slices).toEqual([{ busStartMs: 0, wavStartMs: 0, durationMs: 50_000 }])
  })

  it('tier origin (identity-if-close): wav ≈ bus duration → treated as already aligned', () => {
    const sr = 1000
    const samples = new Float32Array(100_100 / sr * sr) // ~100.1 s
    const { slices, tier } = computeUserSlicesWithTier(
      samples,
      sr,
      [seg(1, 5_000, 15_000)],
      100_000,
      null,
    )
    expect(tier).toBe('origin')
    expect(slices[0]).toMatchObject({ busStartMs: 0, wavStartMs: 0 })
  })
})

describe('silenceRegions + speechTimeMs', () => {
  const model = {
    durationMs: 30_000,
    userSegments: [seg(1, 2_000, 6_000), seg(2, 16_000, 20_000)],
    agentSegments: [
      {
        index: 0,
        turnHint: 1,
        busStartMs: 7_000,
        busEndMs: 11_000,
        wavStartMs: 0,
        durationMs: 4_000,
        starvedMs: 0,
        starvedSpans: [],
        interruption: null,
      },
    ],
  }

  it('returns every dual-lane gap of at least minMs, including lead and tail', () => {
    expect(silenceRegions(model)).toEqual([
      { startMs: 0, endMs: 2_000 }, // lead-in
      { startMs: 11_000, endMs: 16_000 }, // agent end → next user turn
      { startMs: 20_000, endMs: 30_000 }, // tail
    ])
    // the 1 s user→agent gap (6 s → 7 s) is below the 1.5 s threshold
  })

  it('respects a custom minimum gap', () => {
    expect(silenceRegions(model, 800)).toContainEqual({ startMs: 6_000, endMs: 7_000 })
  })

  it('sums speech time across both lanes, merging overlaps', () => {
    expect(speechTimeMs(model)).toBe(12_000)
    const overlapping = {
      ...model,
      agentSegments: [{ ...model.agentSegments[0]!, busStartMs: 5_000, busEndMs: 9_000 }],
    }
    // user 2-6 + agent 5-9 merge into 2-9 (7 s) plus user 16-20 (4 s)
    expect(speechTimeMs(overlapping)).toBe(11_000)
  })
})

describe('clampSlicesToNextStart — the transport can never double-mix a lane', () => {
  const slice = (busStartMs: number, wavStartMs: number, durationMs: number): WavSlice => ({
    busStartMs,
    wavStartMs,
    durationMs,
  })

  it('passes well-formed serial slices through unchanged', () => {
    const slices = [slice(0, 0, 5000), slice(6000, 5000, 4000)]
    expect(clampSlicesToNextStart(slices)).toEqual(slices)
  })

  it('keeps a slice that ends exactly at the next start', () => {
    const slices = [slice(0, 0, 6000), slice(6000, 6000, 4000)]
    expect(clampSlicesToNextStart(slices)).toEqual(slices)
  })

  it('trims a slice that would play past the next slice start (no audible overlap)', () => {
    // The naive-zip barge-in shape: an 11.5 s overlap that would have mixed
    // the same audio twice (256.6–297.8 s vs 286.3 s start, scaled down).
    const clamped = clampSlicesToNextStart([
      slice(256_600, 81_452, 41_180),
      slice(286_300, 92_923, 38_150),
    ])
    expect(clamped).toEqual([
      slice(256_600, 81_452, 29_700), // clamped to the next start
      slice(286_300, 92_923, 38_150),
    ])
  })

  it('sorts unsorted input before clamping', () => {
    const clamped = clampSlicesToNextStart([slice(10_000, 5000, 8000), slice(4000, 0, 8000)])
    expect(clamped).toEqual([slice(4000, 0, 6000), slice(10_000, 5000, 8000)])
  })

  it('drops slices left empty by the clamp (identical starts, zero durations)', () => {
    const clamped = clampSlicesToNextStart([
      slice(1000, 0, 500),
      slice(1000, 500, 2000), // same start: first slice clamps to zero
      slice(5000, 2500, 0), // zero-duration input
    ])
    expect(clamped).toEqual([slice(1000, 500, 2000)])
  })

  it('never extends the last slice', () => {
    expect(clampSlicesToNextStart([slice(0, 0, 3000)])).toEqual([slice(0, 0, 3000)])
  })
})
