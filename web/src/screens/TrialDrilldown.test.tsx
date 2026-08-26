import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { diffLine, TrialDrilldown } from './TrialDrilldown'
import { Transport } from '../drilldown/Transport'
import { agentSlices, clampSlicesToNextStart, type WavSlice } from '../lib/align'
import { buildTimeline } from '../lib/timeline'
import { manifest as liveTrial5Manifest, busEvents as liveTrial5Events } from '../test/fixtures/liveTrial5'

describe('diffLine — plain-language DB diff for the task_completion scorecard', () => {
  it('renders changed / removed / added kinds readably', () => {
    expect(
      diffLine({ kind: 'changed', path: 'orders.ZO-1.status', expected: 'released', actual: 'at_restaurant' }),
    ).toBe('orders.ZO-1.status — expected "released", got "at_restaurant"')
    expect(diffLine({ kind: 'removed', path: 'orders.ZO-1.helper_dispatched', expected: true })).toBe(
      'orders.ZO-1.helper_dispatched — expected true, but it was never set',
    )
    expect(diffLine({ kind: 'added', path: 'riders.DP1.verified', actual: true })).toBe(
      'riders.DP1.verified — unexpectedly set to true',
    )
  })
})

describe('Transport — continuous playback without slicing', () => {
  it('instantiates with continuous parameters and disables silence skipping', () => {
    const transport = new Transport(null, null, 10_000, { skipSilences: true })
    expect(transport.skipSilences).toBe(false)
    transport.skipSilences = true
    expect(transport.skipSilences).toBe(false)
    expect(transport.playing).toBe(false)
    expect(transport.positionMs()).toBe(0)
  })

  it('supports legacy constructor signature gracefully', () => {
    const transport = new Transport(null, null, [], [], [], 5000, { skipSilences: true })
    expect(transport.skipSilences).toBe(false)
    expect(transport.positionMs()).toBe(0)
  })

  it('seeks and clamps within [0, durationMs]', () => {
    const transport = new Transport(null, null, 10_000)
    transport.seek(2500)
    expect(transport.positionMs()).toBe(2500)
    transport.seek(-500)
    expect(transport.positionMs()).toBe(0)
    transport.seek(15_000)
    expect(transport.positionMs()).toBe(10_000)
  })

  it('handles pause and dispose safely', () => {
    const onEnded = vi.fn()
    const transport = new Transport(null, null, 8000, { onEnded })
    transport.seek(1000)
    transport.pause()
    expect(transport.playing).toBe(false)
    expect(transport.positionMs()).toBe(1000)
    transport.dispose()
    expect(transport.playing).toBe(false)
  })
})

// ---------------------------------------------------------------------------
// AudioContext playback — new tests for Task 7
// ---------------------------------------------------------------------------

describe('Transport — AudioContext playback (Task 7)', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('mixBuffer → exactly one buffer source on play (not two)', () => {
    const createdSources: { buffer: unknown; connect: ReturnType<typeof vi.fn>; start: ReturnType<typeof vi.fn>; stop: ReturnType<typeof vi.fn>; onended: null }[] = []
    const mockCtx = {
      state: 'running',
      currentTime: 0,
      createBufferSource: vi.fn(() => {
        const src = { buffer: null as unknown, connect: vi.fn(), start: vi.fn(), stop: vi.fn(), onended: null }
        createdSources.push(src)
        return src
      }),
      createConstantSource: vi.fn(() => ({
        offset: { value: 0 },
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null as ((() => void) | null),
      })),
      destination: {},
      resume: vi.fn().mockResolvedValue(undefined),
      close: vi.fn().mockResolvedValue(undefined),
    }
    vi.stubGlobal('AudioContext', vi.fn(() => mockCtx))

    const mixBuffer = { duration: 2 } as unknown as AudioBuffer
    const userBuffer = { duration: 2 } as unknown as AudioBuffer
    const agentBuffer = { duration: 2 } as unknown as AudioBuffer

    const transport = new Transport(userBuffer, agentBuffer, 1000, { mixBuffer })
    transport.play(0)

    // When mixBuffer is provided, exactly ONE source is created (the mix), not
    // two separate user + agent sources.
    expect(createdSources).toHaveLength(1)
    transport.dispose()
  })

  it('sentinel onended stops started sources and fires the callback', () => {
    const createdSources: { stop: ReturnType<typeof vi.fn> }[] = []
    let capturedSentinel: { onended: (() => void) | null } | null = null

    const mockCtx = {
      state: 'running',
      currentTime: 0,
      createBufferSource: vi.fn(() => {
        const src = { buffer: null as unknown, connect: vi.fn(), start: vi.fn(), stop: vi.fn(), onended: null }
        createdSources.push(src)
        return src
      }),
      createConstantSource: vi.fn(() => {
        const sentinel = {
          offset: { value: 0 },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null as ((() => void) | null),
        }
        capturedSentinel = sentinel
        return sentinel
      }),
      destination: {},
      resume: vi.fn().mockResolvedValue(undefined),
      close: vi.fn().mockResolvedValue(undefined),
    }
    vi.stubGlobal('AudioContext', vi.fn(() => mockCtx))

    const mixBuffer = { duration: 2 } as unknown as AudioBuffer
    const onEnded = vi.fn()
    const transport = new Transport(null, null, 1000, { mixBuffer, onEnded })
    transport.play(0)

    // One buffer source created for the mix
    expect(createdSources).toHaveLength(1)
    expect(capturedSentinel).not.toBeNull()

    // Simulate the sentinel node firing its onended event at timeline end
    capturedSentinel!.onended?.()

    // Buffer sources must be stopped so audio doesn't play beyond the timeline
    expect(createdSources[0]!.stop).toHaveBeenCalled()
    // The onEnded callback must be invoked
    expect(onEnded).toHaveBeenCalledTimes(1)
    // Transport must report not-playing
    expect(transport.playing).toBe(false)

    transport.dispose()
  })
})

// ---------------------------------------------------------------------------
// Transport — per-slice scheduling for legacy agent lane (Task 4)
// ---------------------------------------------------------------------------

/** Minimal mock AudioContext factory — captures created sources for assertion. */
function makeMockCtx() {
  const createdSources: {
    buffer: unknown
    connect: ReturnType<typeof vi.fn>
    start: ReturnType<typeof vi.fn>
    stop: ReturnType<typeof vi.fn>
    onended: null
  }[] = []
  const ctx = {
    state: 'running' as const,
    currentTime: 0,
    createBufferSource: vi.fn(() => {
      const src = {
        buffer: null as unknown,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null as null,
      }
      createdSources.push(src)
      return src
    }),
    createConstantSource: vi.fn(() => ({
      offset: { value: 0 },
      connect: vi.fn(),
      start: vi.fn(),
      stop: vi.fn(),
      onended: null as ((() => void) | null),
    })),
    destination: {},
    resume: vi.fn().mockResolvedValue(undefined),
    close: vi.fn().mockResolvedValue(undefined),
  }
  return { ctx, createdSources }
}

/** Fake AudioBuffer with a given duration (seconds). */
function fakeBuffer(durationS: number): AudioBuffer {
  return { duration: durationS } as unknown as AudioBuffer
}

describe('Transport — legacy slice scheduling (Task 4)', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('(a) 2 agent slices → one source per slice with correct when/offset/duration', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const slices: WavSlice[] = [
      { busStartMs: 0, wavStartMs: 0, durationMs: 2000 },
      { busStartMs: 5000, wavStartMs: 2000, durationMs: 3000 },
    ]
    const agentBuffer = fakeBuffer(10) // 10 s WAV
    const transport = new Transport(null, agentBuffer, 10_000, { agentSlices: slices })
    transport.play(0)

    // One source per slice — no more, no less.
    expect(createdSources).toHaveLength(2)

    const t0 = 0 + 0.05 // ctx.currentTime + 0.05

    // Slice 0: starts immediately, wav at 0 s, duration 2 s.
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0, 0, 2)

    // Slice 1: busStart=5000 ms → scheduled 5 s into the future from t0.
    expect(createdSources[1]!.start).toHaveBeenCalledWith(t0 + 5, 2, 3)

    transport.dispose()
  })

  it('(b) fromBusMs mid-slice → intoSlice offset math is correct', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const slices: WavSlice[] = [
      { busStartMs: 0, wavStartMs: 500, durationMs: 5000 },
    ]
    const agentBuffer = fakeBuffer(10)
    const transport = new Transport(null, agentBuffer, 10_000, { agentSlices: slices })

    // Seek to 2000 ms — inside the only slice (which spans 0-5000 ms).
    transport.play(2000)

    expect(createdSources).toHaveLength(1)
    const t0 = 0 + 0.05
    // intoSlice = 2000 - 0 = 2000 ms → 2 s
    // wavOffset  = (500 + 2000) / 1000 = 2.5 s
    // remaining  = (5000 - 2000) / 1000 = 3 s
    // when       = t0 + max(0, 0 - 2000)/1000 = t0 (already started)
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0, 2.5, 3)

    transport.dispose()
  })

  it('(c) fromBusMs past a slice → that slice is skipped', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const slices: WavSlice[] = [
      { busStartMs: 0, wavStartMs: 0, durationMs: 2000 },     // ends at 2000 ms
      { busStartMs: 5000, wavStartMs: 2000, durationMs: 3000 }, // starts at 5000 ms
    ]
    const agentBuffer = fakeBuffer(10)
    const transport = new Transport(null, agentBuffer, 10_000, { agentSlices: slices })

    // Play from 3000 ms: slice 0 (ends at 2000 ms) must be skipped.
    transport.play(3000)

    // Only slice 1 should create a source.
    expect(createdSources).toHaveLength(1)
    const t0 = 0 + 0.05
    // when = t0 + (5000 - 3000)/1000 = t0 + 2
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0 + 2, 2, 3)

    transport.dispose()
  })

  it('(d) v2/mix path: exactly one source regardless of any slices', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const mixBuffer = fakeBuffer(10)
    const agentBuffer = fakeBuffer(10)
    const slices: WavSlice[] = [
      { busStartMs: 0, wavStartMs: 0, durationMs: 5000 },
      { busStartMs: 5000, wavStartMs: 5000, durationMs: 5000 },
    ]
    const transport = new Transport(null, agentBuffer, 10_000, {
      mixBuffer,
      agentSlices: slices,
    })
    transport.play(0)

    // mixBuffer takes priority: exactly one source (the mix), slice array ignored.
    expect(createdSources).toHaveLength(1)

    transport.dispose()
  })
})

// ---------------------------------------------------------------------------
// Model-level: clampSlicesToNextStart(agentSlices(model)) on liveTrial5 fixture
// ---------------------------------------------------------------------------

describe('agentSlices — liveTrial5 fixture produces correct busStartMs (Task 4)', () => {
  it('slice busStartMs values match the fixture agent_speech_start timestamps', () => {
    const model = buildTimeline(liveTrial5Manifest, liveTrial5Events, [])
    const slices = clampSlicesToNextStart(agentSlices(model))

    // The liveTrial5 fixture has 3 agent_speech_start events.
    expect(slices).toHaveLength(3)

    // busStartMs must equal the agent_speech_start.timestamp_ms values from the fixture.
    const expectedBusStarts = [
      24937.58387499838,
      60953.55723099783,
      101566.40006700763,
    ]
    for (let i = 0; i < expectedBusStarts.length; i++) {
      expect(slices[i]!.busStartMs).toBeCloseTo(expectedBusStarts[i]!, 3)
    }

    // wavStartMs accumulates played durations from prior segments.
    // Segment 0: wavStartMs = 0
    expect(slices[0]!.wavStartMs).toBeCloseTo(0, 3)
    // Segment 1: wavStartMs = duration of segment 0 = 8831.541666666666 ms
    expect(slices[1]!.wavStartMs).toBeCloseTo(8831.541666666666, 3)
    // Segment 2: wavStartMs = 8831.54 + 9311.54 = 18143.08 ms
    expect(slices[2]!.wavStartMs).toBeCloseTo(18143.083333333332, 3)
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown rendering — legacy badge (Task 7)
// ---------------------------------------------------------------------------

/** Manifest with no format_version → pre-v2 legacy bundle */
const legacyManifest = {
  channels: {
    user: { filename: 'user.wav', sample_rate: 16000, duration_ms: 1000, markers: [] },
    agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 1000, markers: [] },
  },
  events: { filename: 'bus_events.jsonl', count: 0 },
  bus_time_ms_at_close: 1000,
  // deliberately omitting format_version → badge must appear
}

const legacyServer = setupServer(
  http.get('/artifacts/test-legacy/manifest.json', () => HttpResponse.json(legacyManifest)),
  http.get('/artifacts/test-legacy/bus_events.jsonl', () => new HttpResponse('')),
  http.get('/artifacts/test-legacy/audit_log.jsonl', () => new HttpResponse('')),
  http.get('/artifacts/test-legacy/completion.json', () => new HttpResponse(null, { status: 404 })),
  http.get('/artifacts/test-legacy/trial_result.json', () => new HttpResponse(null, { status: 404 })),
  http.get('/artifacts/test-legacy/user.wav', () => new HttpResponse(null, { status: 404 })),
  http.get('/artifacts/test-legacy/agent.wav', () => new HttpResponse(null, { status: 404 })),
  http.get('/artifacts/test-legacy/conversation.wav', () => new HttpResponse(null, { status: 404 })),
)

beforeAll(() => legacyServer.listen({ onUnhandledRequest: 'bypass' }))
afterEach(() => {
  legacyServer.resetHandlers()
  vi.unstubAllGlobals()
})
afterAll(() => legacyServer.close())

/** Shared AudioContext stub (no audio decode, state=running). */
function mockAudioContext() {
  return vi.fn(() => ({
    state: 'running',
    currentTime: 0,
    createBufferSource: vi.fn(() => ({
      buffer: null,
      connect: vi.fn(),
      start: vi.fn(),
      stop: vi.fn(),
      onended: null,
    })),
    createConstantSource: vi.fn(() => ({
      offset: { value: 0 },
      connect: vi.fn(),
      start: vi.fn(),
      stop: vi.fn(),
      onended: null,
    })),
    destination: {},
    resume: vi.fn().mockResolvedValue(undefined),
    decodeAudioData: vi.fn().mockRejectedValue(new Error('no audio in test env')),
    close: vi.fn().mockResolvedValue(undefined),
  }))
}

describe('TrialDrilldown — legacy recording badge (Task 7)', () => {
  it('shows "Legacy recording" note when manifest.format_version is absent', async () => {
    vi.stubGlobal('AudioContext', mockAudioContext())

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-legacy']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    expect(await screen.findByText(/legacy recording/i)).toBeInTheDocument()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — version-aware lane captions (Task 3)
// ---------------------------------------------------------------------------

const v2FixtureManifest = {
  format_version: 2,
  channels: {
    user: {
      filename: 'user.wav',
      sample_rate: 16000,
      duration_ms: 1000,
      markers: [],
      timeline_origin_ms: 0,
    },
    agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 1000, markers: [] },
  },
  events: { filename: 'bus_events.jsonl', count: 0 },
  bus_time_ms_at_close: 1000,
}

describe('TrialDrilldown — version-aware lane captions (Task 3)', () => {
  it('shows perspective-true user-lane caption and the appropriate badge for legacy manifest', async () => {
    vi.stubGlobal('AudioContext', mockAudioContext())

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-legacy']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // User lane shows the perspective-true label.
    expect(await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
    // Badge text uses the "approximate" wording (userAlignment is undefined).
    expect(screen.getByText(/replay timing may be approximate/i)).toBeInTheDocument()
  })

  it('shows perspective-true user-lane caption and no legacy badge for v2 manifest', async () => {
    vi.stubGlobal('AudioContext', mockAudioContext())

    // Inject v2 fixture handlers.
    legacyServer.use(
      http.get('/artifacts/test-v2/manifest.json', () => HttpResponse.json(v2FixtureManifest)),
      http.get('/artifacts/test-v2/bus_events.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v2/audit_log.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v2/completion.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2/trial_result.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2/user.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2/agent.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2/conversation.wav', () => new HttpResponse(null, { status: 404 })),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-v2']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // User lane shows the perspective-true caption.
    expect(await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
    // No legacy badge for v2 bundles.
    expect(screen.queryByText(/legacy recording/i)).toBeNull()
  })

  it('keeps format-v3 synchronized bundles on the modern aligned path', async () => {
    vi.stubGlobal('AudioContext', mockAudioContext())
    legacyServer.use(
      http.get('/artifacts/test-v3/manifest.json', () =>
        HttpResponse.json({ ...v2FixtureManifest, format_version: 3 }),
      ),
      http.get('/artifacts/test-v3/bus_events.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v3/audit_log.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v3/completion.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v3/trial_result.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v3/user.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v3/agent.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v3/conversation.wav', () => new HttpResponse(null, { status: 404 })),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-v3']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    expect(await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
    expect(screen.queryByText(/unaligned \(legacy\)/i)).toBeNull()
    expect(screen.queryByText(/re-scheduled from event log/i)).toBeNull()
    expect(screen.queryByText(/legacy recording/i)).toBeNull()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — concat-tier alignment (Task 5)
// ---------------------------------------------------------------------------

/** Pure-concat vintage: WAV duration ≈ Σ sent_ms → concat tier fires.
 *  sent_ms values chosen so the WAV sample count equals the sum exactly
 *  (within 100 ms slack), triggering per-turn slices instead of the
 *  energy-anchoring or identity fallback path. */
const CONCAT_SENT_1 = 3731
const CONCAT_SENT_2 = 3891
const CONCAT_TOTAL_MS = CONCAT_SENT_1 + CONCAT_SENT_2 // 7622

const concatManifest = {
  // no format_version → legacy bundle
  channels: {
    user: {
      filename: 'user.wav',
      sample_rate: 16_000,
      duration_ms: CONCAT_TOTAL_MS,
      markers: [],
    },
    agent: { filename: 'agent.wav', sample_rate: 24_000, duration_ms: 1_000, markers: [] },
  },
  events: { filename: 'bus_events.jsonl', count: 4 },
  bus_time_ms_at_close: 15_000,
}

// Bus events: two user turns whose sent_ms sum to CONCAT_TOTAL_MS.
const concatBusEventsJsonl = [
  `{"timestamp_ms":2000,"type":"user_speech_start","turn_index":1,"duration_ms":${CONCAT_SENT_1}}`,
  `{"timestamp_ms":${2000 + CONCAT_SENT_1},"type":"user_speech_end","turn_index":1,"sent_ms":${CONCAT_SENT_1},"cancelled":false}`,
  `{"timestamp_ms":8000,"type":"user_speech_start","turn_index":2,"duration_ms":${CONCAT_SENT_2}}`,
  `{"timestamp_ms":${8000 + CONCAT_SENT_2},"type":"user_speech_end","turn_index":2,"sent_ms":${CONCAT_SENT_2},"cancelled":false}`,
].join('\n')

describe('TrialDrilldown — concat-tier alignment (Task 5)', () => {
  it('shows "re-anchored from event log" caption and "reconstructed" badge when concat tier fires', async () => {
    // Fake AudioBuffer: WAV duration matches Σ sent_ms exactly → concat tier.
    const SR = 16_000
    const totalSamples = Math.round((CONCAT_TOTAL_MS / 1000) * SR)
    const fakeUserBuffer = {
      sampleRate: SR,
      length: totalSamples,
      duration: CONCAT_TOTAL_MS / 1000,
      numberOfChannels: 1,
      getChannelData: () => new Float32Array(totalSamples),
    } as unknown as AudioBuffer

    vi.stubGlobal(
      'AudioContext',
      vi.fn(() => ({
        state: 'running',
        currentTime: 0,
        createBufferSource: vi.fn(() => ({
          buffer: null,
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        createConstantSource: vi.fn(() => ({
          offset: { value: 0 },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        destination: {},
        resume: vi.fn().mockResolvedValue(undefined),
        // Resolve with the fake buffer so the concat tier logic can run.
        decodeAudioData: vi.fn().mockResolvedValue(fakeUserBuffer),
        close: vi.fn().mockResolvedValue(undefined),
      })),
    )

    legacyServer.use(
      http.get('/artifacts/test-concat/manifest.json', () => HttpResponse.json(concatManifest)),
      http.get('/artifacts/test-concat/bus_events.jsonl', () => new HttpResponse(concatBusEventsJsonl)),
      http.get('/artifacts/test-concat/audit_log.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-concat/completion.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-concat/trial_result.json', () => new HttpResponse(null, { status: 404 })),
      // Return 200 with empty body so decodeAudioData is invoked (it is mocked).
      http.get('/artifacts/test-concat/user.wav', () =>
        new HttpResponse(new Uint8Array(0).buffer, { status: 200, headers: { 'Content-Type': 'audio/wav' } }),
      ),
      http.get('/artifacts/test-concat/agent.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-concat/conversation.wav', () => new HttpResponse(null, { status: 404 })),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-concat']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // WaveformTimeline lane label: perspective-true even for concat tier.
    expect(await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
    // Transport badge: concat tier → "timing reconstructed from event log".
    expect(screen.getByText(/timing reconstructed from event log/i)).toBeInTheDocument()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — end-reason chip via direct trial_result link (regression)
// ---------------------------------------------------------------------------

/** Pins the bug where completion.json's ?alt=media URL broke the $-anchored
 *  regex in loadTrialBundle, causing trial_result to be silently parsed as
 *  CompletionReport and end_reason to appear undefined in the chip. */
describe('TrialDrilldown — end-reason chip via direct trial_result link (regression)', () => {
  it('renders "end: goal_resolved" when completion URL carries ?alt=media query string', async () => {
    vi.stubGlobal(
      'AudioContext',
      vi.fn(() => ({
        state: 'running',
        currentTime: 0,
        createBufferSource: vi.fn(() => ({
          buffer: null,
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        createConstantSource: vi.fn(() => ({
          offset: { value: 0 },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        destination: {},
        resume: vi.fn().mockResolvedValue(undefined),
        decodeAudioData: vi.fn().mockRejectedValue(new Error('no audio in test env')),
        close: vi.fn().mockResolvedValue(undefined),
      })),
    )

    const TRIAL_ID = 'test-end-reason'
    const GCS = 'http://fake-gcs/bucket'

    const v2Manifest = {
      format_version: 2,
      channels: {
        user: { filename: 'user.wav', sample_rate: 16000, duration_ms: 2000, markers: [] },
        agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 2000, markers: [] },
      },
      events: { filename: 'bus_events.jsonl', count: 0 },
      bus_time_ms_at_close: 2000,
    }

    // Inject handlers for this test only; afterEach resets them.
    legacyServer.use(
      // API trial row
      http.get(`/api/trials/${TRIAL_ID}`, () =>
        HttpResponse.json({
          trial_id: TRIAL_ID,
          run_id: 'r1',
          scenario_id: 's1',
          agent_config_id: 'a1',
          perturbation_id: null,
          condition: 'clean',
          trial_index: 0,
          state: 'done',
          rerun_count: 0,
          end_reason: 'goal_resolved',
          resumed: false,
          artifacts: null,
          usage: null,
          gate: null,
          scores: null,
          updated_at: '2026-08-13T00:00:00Z',
        }),
      ),
      // Artifact links: completion carries ?alt=media (fake-gcs style);
      // trial_result is its own separate link — the fix under test.
      http.get(`/api/trials/${TRIAL_ID}/artifacts`, () =>
        HttpResponse.json({
          trial_id: TRIAL_ID,
          signing: 'fake-gcs',
          links: {
            manifest: `${GCS}/manifest.json`,
            completion: `${GCS}/completion.json?alt=media`,
            trial_result: `${GCS}/trial_result.json`,
          },
        }),
      ),
      // Artifact data
      http.get(`${GCS}/manifest.json`, () => HttpResponse.json(v2Manifest)),
      // MSW matches path; query string (?alt=media) is not part of the pattern.
      http.get(`${GCS}/completion.json`, () =>
        HttpResponse.json({ score: 1, hash_actual: 'a', hash_expected: 'a', diffs: [] }),
      ),
      http.get(`${GCS}/trial_result.json`, () =>
        HttpResponse.json({
          trial_id: TRIAL_ID,
          end_reason: 'goal_resolved',
          task_completion: 1,
        }),
      ),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={[`/trials/${TRIAL_ID}`]}>
          <Routes>
            <Route path="/trials/:trialId" element={<TrialDrilldown />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // The chip text "end: goal_resolved" spans two DOM nodes; findByText on the
    // inner mono span pins that end_reason is populated (not undefined).
    expect(await screen.findByText('goal_resolved')).toBeInTheDocument()
  })
})

// ---------------------------------------------------------------------------
// Transport — originMs correction (Task 6)
// ---------------------------------------------------------------------------

describe('Transport — originMs offset correction (Task 6)', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('mix path: play(7000) with originMs=5000 → source.start(t0, 2.0)', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const mixBuffer = fakeBuffer(10) // 10 s WAV
    const transport = new Transport(null, null, 15_000, { mixBuffer, originMs: 5000 })
    transport.play(7000)

    expect(createdSources).toHaveLength(1)
    const t0 = 0 + 0.05
    // wavOffset = (7000 - 5000) / 1000 = 2.0 s; startDelay = 0
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0, 2.0)
    transport.dispose()
  })

  it('mix path: play(3000) with originMs=5000 → source delayed, wav offset 0', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const mixBuffer = fakeBuffer(10)
    const transport = new Transport(null, null, 15_000, { mixBuffer, originMs: 5000 })
    transport.play(3000)

    // Bus time 3000 < originMs 5000: audio hasn't started at that bus position.
    // Source must start 2 s late (delay = (5000 - 3000) / 1000) with wav offset 0.
    expect(createdSources).toHaveLength(1)
    const t0 = 0 + 0.05
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0 + 2.0, 0)
    transport.dispose()
  })

  it('positionMs never runs backwards during the 50 ms scheduling pre-roll', () => {
    const { ctx } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const mixBuffer = fakeBuffer(10)
    const transport = new Transport(null, null, 10_000, { mixBuffer })
    // play() schedules sources at ctx.currentTime + 0.05; ctx.currentTime has
    // NOT advanced yet, so the raw elapsed term is −50 ms. positionMs must
    // clamp at the seek position — pause() right after play(2000) used to
    // rewind the playhead to 1950 ms (and play(0) → pause() to −50 ms).
    transport.play(2000)
    expect(transport.positionMs()).toBe(2000)
    transport.pause()
    expect(transport.positionMs()).toBe(2000)
    transport.dispose()
  })

  it('originMs=0 (legacy): mix path is unchanged — start(t0, fromBusMs/1000)', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const mixBuffer = fakeBuffer(10)
    const transport = new Transport(null, null, 10_000, { mixBuffer })
    transport.play(4000)

    expect(createdSources).toHaveLength(1)
    const t0 = 0 + 0.05
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0, 4.0)
    transport.dispose()
  })

  it('whole-buffer dual-lane: play(7000) with originMs=5000 → both sources start(t0, 2.0)', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    // No mixBuffer, no slices → both lanes use the whole-buffer fallback path.
    const userBuffer = fakeBuffer(10)
    const agentBuffer = fakeBuffer(10)
    const transport = new Transport(userBuffer, agentBuffer, 15_000, { originMs: 5000 })
    transport.play(7000)

    // Both user and agent sources created (no mix, no slices).
    expect(createdSources).toHaveLength(2)
    const t0 = 0 + 0.05
    // wavOffset = (7000 - 5000) / 1000 = 2.0 s; startDelay = 0
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0, 2.0)
    expect(createdSources[1]!.start).toHaveBeenCalledWith(t0, 2.0)
    transport.dispose()
  })

  it('whole-buffer dual-lane: play(3000) with originMs=5000 → both sources start(t0+2.0, 0)', () => {
    const { ctx, createdSources } = makeMockCtx()
    vi.stubGlobal('AudioContext', vi.fn(() => ctx))

    const userBuffer = fakeBuffer(10)
    const agentBuffer = fakeBuffer(10)
    const transport = new Transport(userBuffer, agentBuffer, 15_000, { originMs: 5000 })
    transport.play(3000)

    // Bus time 3000 < originMs 5000 → audio not yet started; delay by 2 s, offset 0.
    expect(createdSources).toHaveLength(2)
    const t0 = 0 + 0.05
    expect(createdSources[0]!.start).toHaveBeenCalledWith(t0 + 2.0, 0)
    expect(createdSources[1]!.start).toHaveBeenCalledWith(t0 + 2.0, 0)
    transport.dispose()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — v2 bundle with timeline_origin_ms passes originMs to Transport
// (Task 6)
// ---------------------------------------------------------------------------

const v2OriginManifest = {
  format_version: 2,
  channels: {
    user: {
      filename: 'user.wav',
      sample_rate: 16000,
      duration_ms: 10000,
      markers: [],
      timeline_origin_ms: 5000,
    },
    agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 10000, markers: [] },
  },
  events: { filename: 'bus_events.jsonl', count: 0 },
  bus_time_ms_at_close: 10000,
}

describe('TrialDrilldown — v2 bundle originMs wired through to Transport (Task 6)', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('play from 0 with originMs=5000 starts mix source at t0+5s with wav offset 0', async () => {
    // Capture ALL AudioBufferSourceNode.start() calls from all AudioContext instances.
    // The decode context never calls createBufferSource; only the playback context does.
    const allSources: Array<{ start: ReturnType<typeof vi.fn> }> = []
    const fakeMixBuffer = { duration: 10.0 } as unknown as AudioBuffer // 10 s mix WAV

    vi.stubGlobal('AudioContext', vi.fn(() => ({
      state: 'running',
      currentTime: 0,
      createBufferSource: vi.fn(() => {
        const src = {
          buffer: null as unknown,
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null as ((() => void) | null),
        }
        allSources.push(src)
        return src
      }),
      createConstantSource: vi.fn(() => ({
        offset: { value: 0 },
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null as ((() => void) | null),
      })),
      destination: {},
      resume: vi.fn().mockResolvedValue(undefined),
      // decodeAudioData resolves so conversationWav sets buffers.mix = fakeMixBuffer
      decodeAudioData: vi.fn().mockResolvedValue(fakeMixBuffer),
      close: vi.fn().mockResolvedValue(undefined),
    })))

    legacyServer.use(
      http.get('/artifacts/test-origin/manifest.json', () => HttpResponse.json(v2OriginManifest)),
      http.get('/artifacts/test-origin/bus_events.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-origin/audit_log.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-origin/completion.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-origin/trial_result.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-origin/user.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-origin/agent.wav', () => new HttpResponse(null, { status: 404 })),
      // Serve fake bytes so decodeWav fetches and decodeAudioData mock fires
      http.get('/artifacts/test-origin/conversation.wav', () =>
        new HttpResponse(new Uint8Array([0]).buffer, {
          status: 200,
          headers: { 'Content-Type': 'audio/wav' },
        }),
      ),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-origin']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // Wait for the v2 label confirming model loaded.
    await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)

    // Wait for the mix buffer to decode so the Play button becomes enabled.
    const playButton = screen.getByRole('button', { name: /^play$/i })
    await waitFor(() => expect(playButton).not.toBeDisabled())

    // Click Play — component calls transport.play(0) with originMs=5000.
    // Expected: startDelayS = (5000 − 0) / 1000 = 5.0, wavOffsetS = 0.
    // t0 = ctx.currentTime + 0.05 = 0.05
    fireEvent.click(playButton)

    const t0 = 0.05 // AudioContext.currentTime=0 + 0.05 lookahead
    // The mix source must start at t0 + 5.0 s (delayed by originMs) with wav offset 0.
    const originSource = allSources.find((s) => {
      const call = s.start.mock.calls[0] as [number, number] | undefined
      if (!call) return false
      return Math.abs(call[0] - (t0 + 5.0)) < 0.01 && call[1] === 0
    })
    expect(originSource, 'mix source must start at t0+5s (originMs delay) with wav offset 0').toBeDefined()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — model badge (Task 9)
// ---------------------------------------------------------------------------

describe('TrialDrilldown — model badge (Task 9)', () => {
  it('shows the config model as a badge in the page header when agent-configs endpoint provides it', async () => {
    vi.stubGlobal(
      'AudioContext',
      vi.fn(() => ({
        state: 'running',
        currentTime: 0,
        createBufferSource: vi.fn(() => ({
          buffer: null,
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        createConstantSource: vi.fn(() => ({
          offset: { value: 0 },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        destination: {},
        resume: vi.fn().mockResolvedValue(undefined),
        decodeAudioData: vi.fn().mockRejectedValue(new Error('no audio')),
        close: vi.fn().mockResolvedValue(undefined),
      })),
    )

    const TRIAL_ID = 'trial-model-badge'
    const CONFIG_ID = 'cfg-badge'
    const MODEL_ID = 'gemini-3.5-flash-lite-live-preview'

    legacyServer.use(
      http.get(`/api/trials/${TRIAL_ID}`, () =>
        HttpResponse.json({
          trial_id: TRIAL_ID,
          run_id: 'r-badge',
          scenario_id: 's-badge',
          agent_config_id: CONFIG_ID,
          perturbation_id: null,
          condition: 'clean',
          trial_index: 0,
          state: 'scored',
          rerun_count: 0,
          end_reason: 'goal_resolved',
          resumed: false,
          artifacts: null,
          usage: null,
          gate: null,
          scores: null,
          updated_at: '2026-08-13T00:00:00Z',
        }),
      ),
      http.get('/api/agent-configs', () =>
        HttpResponse.json([
          {
            config: {
              config_id: CONFIG_ID,
              system_instruction: 'Hi.',
              voice: 'Kore',
              language: 'en-US',
              model: MODEL_ID,
              tools: [],
            },
            updated_at: '2026-08-13T00:00:00Z',
          },
        ]),
      ),
      http.get(`/api/trials/${TRIAL_ID}/artifacts`, () =>
        HttpResponse.json({ trial_id: TRIAL_ID, signing: 'none-local', links: {} }),
      ),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={[`/trials/${TRIAL_ID}`]}>
          <Routes>
            <Route path="/trials/:trialId" element={<TrialDrilldown />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    // The badge appears in the page title with an aria-label.
    expect(await screen.findByLabelText(`model: ${MODEL_ID}`)).toBeInTheDocument()
    expect(screen.getByLabelText(`model: ${MODEL_ID}`)).toHaveTextContent(MODEL_ID)

    vi.unstubAllGlobals()
  })
})

// ---------------------------------------------------------------------------
// TrialDrilldown — perspective-true labels (Task 3)
// ---------------------------------------------------------------------------

const v2MixFixtureManifest = {
  format_version: 2,
  channels: {
    user: {
      filename: 'user.wav',
      sample_rate: 16000,
      duration_ms: 1000,
      markers: [],
      timeline_origin_ms: 0,
    },
    agent: { filename: 'agent.wav', sample_rate: 24000, duration_ms: 1000, markers: [] },
  },
  events: { filename: 'bus_events.jsonl', count: 0 },
  bus_time_ms_at_close: 1000,
}

describe('TrialDrilldown — perspective-true labels (Task 3)', () => {
  it('labels lanes by whose ear they represent', async () => {
    vi.stubGlobal('AudioContext', mockAudioContext())

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-v2']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    expect(await screen.findByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
    expect(screen.getByText(/what the caller heard \(agent leg, as played\)/i)).toBeInTheDocument()

    vi.unstubAllGlobals()
  })

  it('labels the mixed master as a diagnostic mix, not a recording', async () => {
    const fakeMixBuffer = { duration: 1.0 } as unknown as AudioBuffer
    vi.stubGlobal(
      'AudioContext',
      vi.fn(() => ({
        state: 'running',
        currentTime: 0,
        createBufferSource: vi.fn(() => ({
          buffer: null,
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        createConstantSource: vi.fn(() => ({
          offset: { value: 0 },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
          onended: null,
        })),
        destination: {},
        resume: vi.fn().mockResolvedValue(undefined),
        decodeAudioData: vi.fn().mockResolvedValue(fakeMixBuffer),
        close: vi.fn().mockResolvedValue(undefined),
      })),
    )

    legacyServer.use(
      http.get('/artifacts/test-v2-mix/manifest.json', () => HttpResponse.json(v2MixFixtureManifest)),
      http.get('/artifacts/test-v2-mix/bus_events.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v2-mix/audit_log.jsonl', () => new HttpResponse('')),
      http.get('/artifacts/test-v2-mix/completion.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2-mix/trial_result.json', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2-mix/user.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2-mix/agent.wav', () => new HttpResponse(null, { status: 404 })),
      http.get('/artifacts/test-v2-mix/conversation.wav', () =>
        new HttpResponse(new Uint8Array([0]).buffer, {
          status: 200,
          headers: { 'Content-Type': 'audio/wav' },
        }),
      ),
    )

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={['/trials/fixture/test-v2-mix']}>
          <Routes>
            <Route path="/trials/fixture/:bundle" element={<TrialDrilldown fixtureMode />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    expect(await screen.findByText(/diagnostic mix — combines two different ears; not a real acoustic perspective/i)).toBeInTheDocument()

    vi.unstubAllGlobals()
  })
})
