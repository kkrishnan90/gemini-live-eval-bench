/**
 * User-channel alignment + silence-region math (pure, AudioContext-free).
 *
 * Why this exists: user.wav is only bus-aligned for bundles recorded after
 * the recorder grew per-chunk gap filling (those manifests carry
 * `timeline_origin_ms`). Legacy bundles concatenated chunks as they arrived,
 * so the WAV falls progressively behind bus time — measured on the real
 * bundles: 2.3 s short over 105 s (live-trial-5) and 17.1 s short over 145 s
 * (live-pert-combined), and the loss is lumpy, not linear. Playing such a WAV
 * from `busMs / 1000` (and painting it stretched over the bus axis) makes the
 * audible audio lead the painted playhead by seconds.
 *
 * The fix: express user playback as slope-1 slices of the WAV pinned to bus
 * time (exactly how the agent lane already works). Anchors come from
 * `timeline_origin_ms` when the manifest has it; otherwise from energy-based
 * speech-onset detection matched to the recorded user_speech_start events.
 * Validated against both real bundles: anchor error ≤ 50 ms except one noisy
 * turn at ~600 ms (vs. multi-second drift without alignment).
 */

import type { TimelineModel, UserSegment } from './timeline'

/** A slope-1 slice of a WAV scheduled at a bus time (shared with playback + painting). */
export interface WavSlice {
  busStartMs: number
  wavStartMs: number
  durationMs: number
}

export interface SpeechRun {
  startMs: number
  endMs: number
}

export interface Anchor {
  busMs: number
  wavMs: number
}

export const ENERGY_FRAME_MS = 50

/** Mean-abs energy per fixed frame (default 50 ms), normalized to [0, 1]. */
export function frameEnergies(
  samples: Float32Array,
  sampleRate: number,
  frameMs: number = ENERGY_FRAME_MS,
): Float32Array {
  const win = Math.max(1, Math.round((sampleRate * frameMs) / 1000))
  const frames = Math.floor(samples.length / win)
  const out = new Float32Array(frames)
  for (let f = 0; f < frames; f++) {
    let sum = 0
    const base = f * win
    for (let i = 0; i < win; i++) sum += Math.abs(samples[base + i] ?? 0)
    out[f] = sum / win
  }
  return out
}

function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return 0
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))] ?? 0
}

/**
 * Detect speech runs with an adaptive threshold: floor = p20 of frame energy,
 * peak = p95; voiced when energy > floor + 0.35 * (peak - floor). Runs closed
 * after >= 1.5 s below threshold; runs shorter than 800 ms dropped. The 0.35
 * factor was tuned so background-noise perturbations (live-pert-combined has
 * a loud noise floor) do not read as speech.
 */
export function detectSpeechRuns(
  energies: Float32Array,
  frameMs: number = ENERGY_FRAME_MS,
): SpeechRun[] {
  const sorted = Array.from(energies).sort((a, b) => a - b)
  const floor = percentile(sorted, 0.2)
  const peak = percentile(sorted, 0.95)
  const threshold = floor + 0.35 * (peak - floor)
  const runs: SpeechRun[] = []
  let cur: { startMs: number; endMs: number } | null = null
  let silenceMs = 0
  const push = () => {
    if (cur && cur.endMs - cur.startMs >= 800) runs.push({ ...cur })
    cur = null
  }
  for (let f = 0; f < energies.length; f++) {
    const t = f * frameMs
    if ((energies[f] ?? 0) > threshold) {
      if (cur) cur.endMs = t + frameMs
      else cur = { startMs: t, endMs: t + frameMs }
      silenceMs = 0
    } else if (cur) {
      silenceMs += frameMs
      if (silenceMs >= 1500) push()
    }
  }
  push()
  return runs
}

/**
 * Refine a run's onset given the known speech duration (bus `sent_ms`): slide
 * a duration-long window across the run and take the offset with maximal
 * energy mass. This snaps past leading noise bursts that merged into the run.
 */
export function refineOnset(
  energies: Float32Array,
  run: SpeechRun,
  speechDurationMs: number,
  frameMs: number = ENERGY_FRAME_MS,
): number {
  const lastStart = run.endMs - speechDurationMs
  if (lastStart <= run.startMs) return run.startMs
  const prefix = new Float64Array(energies.length + 1)
  for (let f = 0; f < energies.length; f++) prefix[f + 1] = (prefix[f] ?? 0) + (energies[f] ?? 0)
  const mass = (aMs: number, bMs: number) => {
    const a = Math.max(0, Math.floor(aMs / frameMs))
    const b = Math.min(energies.length, Math.floor(bMs / frameMs))
    return (prefix[b] ?? 0) - (prefix[a] ?? 0)
  }
  let best = run.startMs
  let bestMass = -1
  for (let t = run.startMs; t <= lastStart; t += frameMs) {
    const m = mass(t, t + speechDurationMs)
    if (m > bestMass) {
      bestMass = m
      best = t
    }
  }
  return best
}

/**
 * Match detected speech runs to recorded user turns, one anchor per turn.
 * Only trusted when the counts agree (both real bundles do); on mismatch we
 * return no anchors and the caller falls back to an unaligned single slice.
 */
export function detectUserAnchors(
  energies: Float32Array,
  segments: UserSegment[],
  frameMs: number = ENERGY_FRAME_MS,
): Anchor[] {
  const turns = [...segments].sort((a, b) => a.busStartMs - b.busStartMs)
  if (!turns.length) return []
  const runs = detectSpeechRuns(energies, frameMs)
  if (runs.length !== turns.length) return []
  const anchors: Anchor[] = []
  for (let i = 0; i < turns.length; i++) {
    const seg = turns[i]
    const run = runs[i]
    if (!seg || !run) return []
    const wavMs = refineOnset(energies, run, seg.busEndMs - seg.busStartMs, frameMs)
    anchors.push({ busMs: seg.busStartMs, wavMs })
  }
  // Anchors must be strictly increasing in both coordinates to be playable.
  for (let i = 1; i < anchors.length; i++) {
    const prev = anchors[i - 1]
    const cur = anchors[i]
    if (!prev || !cur || cur.wavMs <= prev.wavMs || cur.busMs <= prev.busMs) return []
  }
  return anchors
}

/** Tolerance under which a WAV is treated as already bus-aligned end to end. */
const ALIGNED_SLACK_MS = 250

/**
 * Build the user channel's playback slices.
 *
 * Priority: manifest `timeline_origin_ms` (exact, gap-filled recorders) >
 * near-equal durations (already aligned) > measured per-turn anchors >
 * unaligned single slice (legacy status quo). Slices are slope-1; where the
 * recorder lost time, the loss lands as silence just before the next anchor.
 * A slice longer than its bus interval is clamped; a WAV shorter than the bus
 * timeline simply ends early (padding is implicit silence).
 */
export function buildUserSlices(
  wavDurationMs: number,
  busDurationMs: number,
  timelineOriginMs: number | null,
  anchors: Anchor[],
): WavSlice[] {
  if (wavDurationMs <= 0) return []
  if (timelineOriginMs !== null && Number.isFinite(timelineOriginMs)) {
    return [{ busStartMs: timelineOriginMs, wavStartMs: 0, durationMs: wavDurationMs }]
  }
  if (Math.abs(wavDurationMs - busDurationMs) <= ALIGNED_SLACK_MS || !anchors.length) {
    return [{ busStartMs: 0, wavStartMs: 0, durationMs: wavDurationMs }]
  }
  const slices: WavSlice[] = []
  const first = anchors[0]!
  if (first.wavMs > 0) {
    // Lead-in audio before the first anchor, aligned so it ENDS at the anchor.
    const busStart = first.busMs - first.wavMs
    const trim = busStart < 0 ? -busStart : 0
    const durationMs = first.wavMs - trim
    if (durationMs > 0) {
      slices.push({ busStartMs: busStart + trim, wavStartMs: trim, durationMs })
    }
  }
  for (let i = 0; i < anchors.length; i++) {
    const a = anchors[i]!
    const nextWav = anchors[i + 1]?.wavMs ?? wavDurationMs
    const nextBus = anchors[i + 1]?.busMs ?? Math.max(busDurationMs, a.busMs + (nextWav - a.wavMs))
    const durationMs = Math.min(nextWav - a.wavMs, nextBus - a.busMs)
    if (durationMs > 0) slices.push({ busStartMs: a.busMs, wavStartMs: a.wavMs, durationMs })
  }
  return slices
}

export type UserAlignmentTier = 'origin' | 'concat' | 'anchored' | 'unaligned'

/**
 * Compute user-channel playback slices AND report which tier of the priority
 * chain fired, so callers can surface `userAlignment` on the model without
 * running the detection twice.
 *
 * Priority chain (most-exact first):
 *  1. `timeline_origin_ms` present → single origin slice ('origin')
 *  2. Pure-concat vintage: |wav duration − Σ sent_ms| ≤ 100 ms → per-turn
 *     slices with wavStartMs = cumulative sent_ms ('concat')
 *  3. WAV ≈ bus duration (already aligned, ≤ 250 ms slack) → identity slice,
 *     reported as 'origin' (effectively clock-aligned)
 *  4. Energy-based per-turn onset anchoring → 'anchored'
 *  5. Unaligned identity fallback → 'unaligned'
 */
export function computeUserSlicesWithTier(
  samples: Float32Array,
  sampleRate: number,
  segments: UserSegment[],
  busDurationMs: number,
  timelineOriginMs: number | null,
): { slices: WavSlice[]; tier: UserAlignmentTier } {
  const wavDurationMs = (samples.length / sampleRate) * 1000
  if (wavDurationMs <= 0) return { slices: [], tier: 'unaligned' }

  // Tier 1: exact origin placement (gap-filling recorders with timeline_origin_ms).
  if (timelineOriginMs !== null && Number.isFinite(timelineOriginMs)) {
    return {
      slices: [{ busStartMs: timelineOriginMs, wavStartMs: 0, durationMs: wavDurationMs }],
      tier: 'origin',
    }
  }

  // Tier 2: pure-concat vintage — the WAV is a direct concatenation of user
  // speech segments with no inter-turn silence. Detected when wav duration ≈ Σ
  // sent_ms (busEndMs−busStartMs) across all turns. Cancelled turns consume
  // their partial length (sent_ms is already the partial value).
  const sortedSegs = [...segments].sort((a, b) => a.busStartMs - b.busStartMs)
  const sumSentMs = sortedSegs.reduce((acc, s) => acc + (s.busEndMs - s.busStartMs), 0)
  if (sortedSegs.length > 0 && Math.abs(wavDurationMs - sumSentMs) <= 100) {
    let wavCursor = 0
    const rawSlices: WavSlice[] = sortedSegs.map((seg) => {
      const durationMs = seg.busEndMs - seg.busStartMs
      const slice: WavSlice = { busStartMs: seg.busStartMs, wavStartMs: wavCursor, durationMs }
      wavCursor += durationMs
      return slice
    })
    return { slices: clampSlicesToNextStart(rawSlices), tier: 'concat' }
  }

  // Tier 3: WAV already close to bus duration — treat as aligned. No heuristic
  // slicing needed; a single identity slice is effectively exact.
  if (Math.abs(wavDurationMs - busDurationMs) <= ALIGNED_SLACK_MS) {
    return {
      slices: [{ busStartMs: 0, wavStartMs: 0, durationMs: wavDurationMs }],
      tier: 'origin',
    }
  }

  // Tier 4: energy-based per-turn onset anchoring.
  if (sortedSegs.length > 0) {
    const anchors = detectUserAnchors(frameEnergies(samples, sampleRate), segments)
    if (anchors.length > 0) {
      return {
        slices: buildUserSlices(wavDurationMs, busDurationMs, null, anchors),
        tier: 'anchored',
      }
    }
  }

  // Tier 5: unaligned identity fallback.
  return {
    slices: [{ busStartMs: 0, wavStartMs: 0, durationMs: wavDurationMs }],
    tier: 'unaligned',
  }
}

/**
 * Convenience: compute user-channel playback slices from raw decoded samples.
 * Existing public API — delegates to computeUserSlicesWithTier so the existing
 * signature is fully backward-compatible and align.test.ts passes unmodified.
 */
export function computeUserSlices(
  samples: Float32Array,
  sampleRate: number,
  segments: UserSegment[],
  busDurationMs: number,
  timelineOriginMs: number | null,
): WavSlice[] {
  return computeUserSlicesWithTier(samples, sampleRate, segments, busDurationMs, timelineOriginMs)
    .slices
}

/** Agent segments already carry bus + as-played wav positions; reuse as slices. */
export function agentSlices(model: Pick<TimelineModel, 'agentSegments'>): WavSlice[] {
  return model.agentSegments.map((s) => ({
    busStartMs: s.busStartMs,
    wavStartMs: s.wavStartMs,
    durationMs: s.durationMs,
  }))
}

/**
 * Defense against malformed inputs at the last stage before the speaker: a
 * single serial channel can never play two things at once, so no slice may
 * extend past the next slice's start. Overlapping slices would double-mix the
 * shared interval (the same audio audible twice). Well-formed slices pass
 * through unchanged; overlapping ones are trimmed, empty ones dropped.
 */
export function clampSlicesToNextStart(slices: WavSlice[]): WavSlice[] {
  const sorted = [...slices].sort((a, b) => a.busStartMs - b.busStartMs)
  const out: WavSlice[] = []
  for (let i = 0; i < sorted.length; i++) {
    const s = sorted[i]!
    const nextStartMs = sorted[i + 1]?.busStartMs ?? Infinity
    const durationMs = Math.min(s.durationMs, nextStartMs - s.busStartMs)
    if (durationMs > 0) out.push({ busStartMs: s.busStartMs, wavStartMs: s.wavStartMs, durationMs })
  }
  return out
}

// ---------------------------------------------------------------------------
// Silence regions (both lanes quiet) for skip-ahead playback.

export interface SilenceRegion {
  startMs: number
  endMs: number
}

function mergedSpeechIntervals(
  model: Pick<TimelineModel, 'userSegments' | 'agentSegments'>,
): SilenceRegion[] {
  const spans = [
    ...model.userSegments.map((s) => ({ startMs: s.busStartMs, endMs: s.busEndMs })),
    ...model.agentSegments.map((s) => ({ startMs: s.busStartMs, endMs: s.busEndMs })),
  ]
    .filter((s) => s.endMs > s.startMs)
    .sort((a, b) => a.startMs - b.startMs)
  const merged: SilenceRegion[] = []
  for (const s of spans) {
    const last = merged[merged.length - 1]
    if (last && s.startMs <= last.endMs) last.endMs = Math.max(last.endMs, s.endMs)
    else merged.push({ ...s })
  }
  return merged
}

/**
 * Regions of the bus timeline where NEITHER lane has speech, at least `minMs`
 * long — the skippable dead air between turns (sim brain + TTS synthesis).
 */
export function silenceRegions(
  model: Pick<TimelineModel, 'userSegments' | 'agentSegments' | 'durationMs'>,
  minMs = 1500,
): SilenceRegion[] {
  const speech = mergedSpeechIntervals(model)
  const out: SilenceRegion[] = []
  let cursor = 0
  for (const s of speech) {
    if (s.startMs - cursor >= minMs) out.push({ startMs: cursor, endMs: s.startMs })
    cursor = Math.max(cursor, s.endMs)
  }
  if (model.durationMs - cursor >= minMs) out.push({ startMs: cursor, endMs: model.durationMs })
  return out
}

/** Total ms where at least one lane has speech (the "speech time" of the call). */
export function speechTimeMs(model: Pick<TimelineModel, 'userSegments' | 'agentSegments'>): number {
  return mergedSpeechIntervals(model).reduce((sum, s) => sum + (s.endMs - s.startMs), 0)
}
