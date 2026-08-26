/**
 * WaveformTimeline geometry tests.
 *
 * jsdom's canvas getContext() returns null (no WebGL/2D implementation),
 * so full render tests are disproportionate to maintain. Instead we test the
 * extracted pure helper `hatchExtent`, which owns all of the interrupted-turn
 * hatch geometry. The component delegates to this helper, so correctness here
 * implies correctness in the painted output.
 *
 * Fixture values come from the "barge-in with a partially played utterance"
 * describe block in lib/timeline.test.ts (lines 315-357):
 *   busStartMs=20000, played_ms=2990, unplayed_ms=7000, timeline 60000 ms.
 */

import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { hatchExtent, peaksForRange, starvedExtents, unconfirmedExtents, WaveformTimeline } from './WaveformTimeline'
import type { AgentSegment, Interruption, TimelineModel } from '../lib/timeline'

/** Build a minimal interrupted AgentSegment for test use. */
function interruptedSeg(
  busStartMs: number,
  playedMs: number,
  unplayedMs: number | null,
): AgentSegment {
  return {
    index: 0,
    turnHint: 1,
    busStartMs,
    // timeline.ts closes interrupted segments at busStartMs + playedMs
    busEndMs: busStartMs + playedMs,
    wavStartMs: 0,
    durationMs: playedMs,
    starvedMs: 0,
    starvedSpans: [],
    interruption: {
      busMs: busStartMs + playedMs,
      kind: 'caller_bargein',
      provenance: 'heuristic',
      playedMs,
      unplayedMs,
      segmentIndex: 0,
    },
  }
}

/** Build a non-interrupted AgentSegment. */
function cleanSeg(busStartMs: number, durationMs: number): AgentSegment {
  return {
    index: 0,
    turnHint: null,
    busStartMs,
    busEndMs: busStartMs + durationMs,
    wavStartMs: 0,
    durationMs,
    starvedMs: 0,
    starvedSpans: [],
    interruption: null,
  }
}

/** Build a segment with starvation spans. */
function starvedSeg(
  busStartMs: number,
  durationMs: number,
  starvedSpans: Array<{ startMs: number; durMs: number }>,
): AgentSegment {
  const starvedMs = starvedSpans.reduce((s, sp) => s + sp.durMs, 0)
  return {
    index: 0,
    turnHint: null,
    busStartMs,
    busEndMs: busStartMs + durationMs + starvedMs,
    wavStartMs: 0,
    durationMs,
    starvedMs,
    starvedSpans,
    interruption: null,
  }
}

describe('hatchExtent — unplayed-tail geometry', () => {
  // From timeline.test.ts fixture: turn starts at 20000, played 2990, unplayed 7000
  it('spans busStart+playedMs → busStart+playedMs+unplayedMs', () => {
    const seg = interruptedSeg(20000, 2990, 7000)
    expect(hatchExtent(seg, 60000)).toEqual({ startMs: 22990, endMs: 29990 })
  })

  it('caps endMs at durationMs when the tail overruns the timeline', () => {
    // same segment but with a very short timeline (25000 ms)
    const seg = interruptedSeg(20000, 2990, 7000)
    expect(hatchExtent(seg, 25000)).toEqual({ startMs: 22990, endMs: 25000 })
  })

  it('returns null when unplayedMs is 0 (no region to shade)', () => {
    const seg = interruptedSeg(20000, 2990, 0)
    expect(hatchExtent(seg, 60000)).toBeNull()
  })

  it('returns null when unplayedMs is null', () => {
    const seg = interruptedSeg(20000, 2990, null)
    expect(hatchExtent(seg, 60000)).toBeNull()
  })

  it('returns null for a non-interrupted segment', () => {
    const seg = cleanSeg(1000, 10000)
    expect(hatchExtent(seg, 60000)).toBeNull()
  })

  it('returns null when playedMs is null (no cut point known)', () => {
    const seg: AgentSegment = {
      ...interruptedSeg(20000, 0, 7000),
      interruption: {
        busMs: 20000,
        kind: 'caller_bargein',
        provenance: 'heuristic',
        playedMs: null,
        unplayedMs: 7000,
        segmentIndex: 0,
      },
    }
    expect(hatchExtent(seg, 60000)).toBeNull()
  })

  it('works for segments at any bus position (not just t=20000)', () => {
    // Ensure the math is relative to busStartMs, not hard-coded
    const seg = interruptedSeg(5000, 1500, 3000)
    expect(hatchExtent(seg, 60000)).toEqual({ startMs: 6500, endMs: 9500 })
  })
})

// ---------------------------------------------------------------------------
// Task 2: marker rendering per interruption kind
//
// jsdom has no canvas implementation, so we skip canvas drawing assertions.
// The JSX marker buttons are DOM elements, though, and are testable. Each
// Interruption.kind maps to a distinct aria-label prefix used by the buttons.
// ---------------------------------------------------------------------------

/** Minimal TimelineModel for rendering marker buttons. */
function mkModel(interruptions: Interruption[], unconfirmedSpans: TimelineModel['unconfirmedSpans'] = []): TimelineModel {
  return {
    durationMs: 10_000,
    userSegments: [],
    agentSegments: [],
    interruptions,
    toolMarkers: [],
    simBrain: [],
    transcript: [],
    formatVersion: null,
    timelineOriginMs: null,
    unconfirmedSpans,
  }
}

/** Build a bare Interruption marker for render tests. */
function mkInterruption(
  kind: Interruption['kind'],
  provenance: Interruption['provenance'] = 'cause',
  busMs = 5000,
): Interruption {
  return { busMs, kind, provenance, playedMs: null, unplayedMs: null, segmentIndex: null }
}

describe('WaveformTimeline — interruption marker buttons per kind', () => {
  const defaultProps = {
    userBuffer: null,
    agentBuffer: null,
    userSlices: [] as never[],
    playheadMs: 0,
    onSeek: () => {},
    dark: false,
  }

  it('renders a caller_bargein button with barge-in aria-label', () => {
    render(<WaveformTimeline model={mkModel([mkInterruption('caller_bargein')])} {...defaultProps} />)
    expect(screen.getByRole('button', { name: /caller barge-in/i })).toBeInTheDocument()
  })

  it('renders a model_yield button with model-yielded aria-label', () => {
    render(<WaveformTimeline model={mkModel([mkInterruption('model_yield')])} {...defaultProps} />)
    expect(screen.getByRole('button', { name: /model yielded/i })).toBeInTheDocument()
  })

  it('renders a bench_cut button with bench-cut aria-label', () => {
    render(<WaveformTimeline model={mkModel([mkInterruption('bench_cut')])} {...defaultProps} />)
    expect(screen.getByRole('button', { name: /bench cut/i })).toBeInTheDocument()
  })

  it('renders heuristic-provenance markers with a dashed title suffix', () => {
    render(
      <WaveformTimeline
        model={mkModel([mkInterruption('caller_bargein', 'heuristic')])}
        {...defaultProps}
      />,
    )
    // The button must exist and its title/aria-label should indicate reconstruction.
    const btn = screen.getByRole('button', { name: /caller barge-in/i })
    expect(btn).toBeInTheDocument()
    expect(btn.getAttribute('title')).toMatch(/reconstructed/i)
  })
})

// ---------------------------------------------------------------------------
// Task 4: starvation span geometry (starvedExtents pure helper)
// ---------------------------------------------------------------------------

describe('starvedExtents — starvation span geometry', () => {
  // startMs is stall-onset = underrun_ts - durMs (the refill instant - gap)
  it('returns an endMs for each starved span (startMs + durMs)', () => {
    const seg = starvedSeg(1000, 1400, [{ startMs: 1100, durMs: 300 }])
    expect(starvedExtents(seg)).toEqual([{ startMs: 1100, endMs: 1400 }])
  })

  it('handles multiple starvation spans', () => {
    const seg = starvedSeg(0, 2700, [
      { startMs: 400, durMs: 100 },
      { startMs: 1000, durMs: 200 },
    ])
    expect(starvedExtents(seg)).toEqual([
      { startMs: 400, endMs: 500 },
      { startMs: 1000, endMs: 1200 },
    ])
  })

  it('returns empty array when there are no starved spans', () => {
    const seg = cleanSeg(0, 5000)
    expect(starvedExtents(seg)).toEqual([])
  })

  it('renders starvation marker buttons with the correct per-span tooltip text', () => {
    const model: TimelineModel = {
      durationMs: 10_000,
      userSegments: [],
      agentSegments: [starvedSeg(1000, 1400, [{ startMs: 1100, durMs: 300 }])],
      interruptions: [],
      toolMarkers: [],
      simBrain: [],
      transcript: [],
      formatVersion: null,
      timelineOriginMs: null,
      unconfirmedSpans: [],
    }
    const defaultProps = {
      userBuffer: null,
      agentBuffer: null,
      userSlices: [] as never[],
      playheadMs: 0,
      onSeek: () => {},
      dark: false,
    }
    render(<WaveformTimeline model={model} {...defaultProps} />)
    const btn = screen.getByRole('button', { name: /playout starvation/i })
    expect(btn).toBeInTheDocument()
    expect(btn.getAttribute('title')).toMatch(/playout starved 300 ms/)
    expect(btn.getAttribute('title')).toMatch(/network\/generation stall/)
    expect(btn.getAttribute('title')).toMatch(/silence was audible/)
  })

  it('each span button title carries its own duration (not the aggregate)', () => {
    // Two underruns: 100 ms and 200 ms. Each button must report its OWN span.
    const model: TimelineModel = {
      durationMs: 10_000,
      userSegments: [],
      agentSegments: [
        starvedSeg(0, 2700, [
          { startMs: 400, durMs: 100 },
          { startMs: 1000, durMs: 200 },
        ]),
      ],
      interruptions: [],
      toolMarkers: [],
      simBrain: [],
      transcript: [],
      formatVersion: null,
      timelineOriginMs: null,
      unconfirmedSpans: [],
    }
    const defaultProps = {
      userBuffer: null,
      agentBuffer: null,
      userSlices: [] as never[],
      playheadMs: 0,
      onSeek: () => {},
      dark: false,
    }
    render(<WaveformTimeline model={model} {...defaultProps} />)
    const btns = screen.getAllByRole('button', { name: /playout starvation/i })
    expect(btns).toHaveLength(2)
    // First span: 100 ms — must NOT say 300 ms (the aggregate)
    expect(btns[0]!.getAttribute('title')).toMatch(/playout starved 100 ms/)
    expect(btns[0]!.getAttribute('title')).not.toMatch(/playout starved 300 ms/)
    // Second span: 200 ms
    expect(btns[1]!.getAttribute('title')).toMatch(/playout starved 200 ms/)
  })
})

// ---------------------------------------------------------------------------
// Task 5: uplink receipt honesty — unconfirmedExtents pure helper + badge strip
// ---------------------------------------------------------------------------

describe('unconfirmedExtents — span geometry helper', () => {
  it('maps each span to { startMs, endMs } = { startMs, startMs + durMs }', () => {
    const spans = [{ startMs: 1000, durMs: 60 }]
    expect(unconfirmedExtents(spans)).toEqual([{ startMs: 1000, endMs: 1060 }])
  })

  it('handles multiple spans', () => {
    const spans = [
      { startMs: 500, durMs: 40 },
      { startMs: 2000, durMs: 60 },
    ]
    expect(unconfirmedExtents(spans)).toEqual([
      { startMs: 500, endMs: 540 },
      { startMs: 2000, endMs: 2060 },
    ])
  })

  it('returns empty array for no spans', () => {
    expect(unconfirmedExtents([])).toEqual([])
  })
})

describe('WaveformTimeline — uplink_delivery_unconfirmed tooltip buttons on user lane', () => {
  const defaultProps = {
    userBuffer: null,
    agentBuffer: null,
    userSlices: [] as never[],
    playheadMs: 0,
    onSeek: () => {},
    dark: false,
  }

  it('renders a tooltip button for each unconfirmed span with correct aria-label', () => {
    const model = mkModel([], [{ startMs: 1000, durMs: 60 }])
    render(<WaveformTimeline model={model} {...defaultProps} />)
    const btn = screen.getByRole('button', { name: /unconfirmed delivery/i })
    expect(btn).toBeInTheDocument()
    expect(btn.getAttribute('title')).toMatch(/recorded, delivery unconfirmed/i)
    expect(btn.getAttribute('title')).toMatch(/session reconnect/i)
  })

  it('renders one button per span (two spans = two buttons)', () => {
    const model = mkModel([], [
      { startMs: 1000, durMs: 60 },
      { startMs: 3000, durMs: 40 },
    ])
    render(<WaveformTimeline model={model} {...defaultProps} />)
    const btns = screen.getAllByRole('button', { name: /unconfirmed delivery/i })
    expect(btns).toHaveLength(2)
  })

  it('renders no unconfirmed buttons when there are no spans', () => {
    const model = mkModel([], [])
    render(<WaveformTimeline model={model} {...defaultProps} />)
    expect(screen.queryByRole('button', { name: /unconfirmed delivery/i })).toBeNull()
  })
})

// ---------------------------------------------------------------------------
// peaksForRange — time-scale contract for buffers shorter than the bus range
// ---------------------------------------------------------------------------

describe('peaksForRange — buffer shorter than the requested range', () => {
  /** Fake mono AudioBuffer: 1 kHz sample rate, given samples. */
  function fakeAudioBuffer(samples: number[]): AudioBuffer {
    const data = new Float32Array(samples)
    return {
      sampleRate: 1000,
      duration: samples.length / 1000,
      getChannelData: () => data,
    } as unknown as AudioBuffer
  }

  it('keeps the range time scale: content stays in the first half, tail reads silent', () => {
    // 1000 samples (1 s) of full-scale signal, but the requested range is
    // 2000 ms (the bus timeline). With 20 buckets each bucket covers 100 ms:
    // buckets 0-9 cover the WAV, buckets 10-19 are past the end (silence).
    // The OLD clamped-span behavior stretched the 1 s WAV across all 20
    // buckets — painting the waveform at 2x slow motion vs the audio.
    const buf = fakeAudioBuffer(new Array<number>(1000).fill(1))
    const peaks = peaksForRange(buf, 0, 2000, 20)
    for (let b = 0; b < 10; b++) expect(peaks[b], 'bucket ' + b).toBe(1)
    for (let b = 10; b < 20; b++) expect(peaks[b], 'bucket ' + b).toBe(0)
  })

  it('is unchanged when the range matches the buffer exactly', () => {
    const buf = fakeAudioBuffer([...new Array<number>(500).fill(1), ...new Array<number>(500).fill(0)])
    const peaks = peaksForRange(buf, 0, 1000, 10)
    for (let b = 0; b < 5; b++) expect(peaks[b]).toBe(1)
    for (let b = 5; b < 10; b++) expect(peaks[b]).toBe(0)
  })
})

