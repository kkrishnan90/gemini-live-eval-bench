import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { diffLine, TrialDrilldown } from './TrialDrilldown'
import { Transport } from '../drilldown/Transport'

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
  it('shows "unaligned (legacy)" user-lane caption and the approximate-badge for legacy manifest', async () => {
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

    // User lane shows unaligned (legacy) since formatVersion is null.
    expect(await screen.findByText(/unaligned \(legacy\)/)).toBeInTheDocument()
    // Badge text uses the "approximate" wording (userAlignment is undefined).
    expect(screen.getByText(/replay timing may be approximate/i)).toBeInTheDocument()
  })

  it('shows "aligned to bus time" user-lane caption and no badge for v2 manifest', async () => {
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

    // User lane shows the v2 caption.
    expect(await screen.findByText(/aligned to bus time/)).toBeInTheDocument()
    // No legacy badge for v2 bundles.
    expect(screen.queryByText(/legacy recording/i)).toBeNull()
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
