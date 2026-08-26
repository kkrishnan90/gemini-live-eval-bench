import { describe, expect, it } from 'vitest'
import { auditToolEvents, busEvents, manifest } from '../test/fixtures/liveTrial5'
import {
  agentWavMsAtBus,
  buildTimeline,
  busMsAtAgentWav,
  normalizeUtterance,
  parseJsonl,
  type BusEvent,
  type TrialManifest,
} from './timeline'

/**
 * The fixture is the REAL artifacts/live-trial-5 bundle; every expected value
 * below is a genuine recorded bus timestamp from that trial.
 */
describe('buildTimeline — live-trial-5 bus events → marker positions', () => {
  const model = buildTimeline(manifest, busEvents, auditToolEvents)

  it('uses the manifest close time as the timeline duration', () => {
    expect(model.durationMs).toBeCloseTo(105540.48702199361, 6)
  })

  it('maps the three user turns to their recorded start + sent_ms extents', () => {
    expect(model.userSegments).toHaveLength(3)
    const [t1, t2, t3] = model.userSegments
    expect(t1?.turnIndex).toBe(1)
    expect(t1?.busStartMs).toBeCloseTo(8894.640029000584, 6)
    expect(t1?.busEndMs).toBeCloseTo(8894.640029000584 + 14251.0, 6)
    expect(t2?.busStartMs).toBeCloseTo(43413.87612899416, 6)
    expect(t2?.busEndMs).toBeCloseTo(43413.87612899416 + 15291.0, 6)
    expect(t3?.busStartMs).toBeCloseTo(82317.75038900378, 6)
    expect(t3?.cancelled).toBe(false)
  })

  it('maps agent turns to bus ranges and cumulative as-played wav offsets', () => {
    expect(model.agentSegments).toHaveLength(3)
    const [s0, s1, s2] = model.agentSegments
    // segment 0: starts at its recorded bus time, at wav offset 0
    expect(s0?.busStartMs).toBeCloseTo(24937.58387499838, 6)
    expect(s0?.durationMs).toBeCloseTo(8831.541666666666, 6)
    expect(s0?.wavStartMs).toBe(0)
    expect(s0?.busEndMs).toBeCloseTo(24937.58387499838 + 8831.541666666666, 6)
    // segment 1: wav offset = duration of segment 0 (agent.wav is as-played)
    expect(s1?.busStartMs).toBeCloseTo(60953.55723099783, 6)
    expect(s1?.wavStartMs).toBeCloseTo(8831.541666666666, 6)
    // segment 2: cumulative offset of segments 0+1
    expect(s2?.busStartMs).toBeCloseTo(101566.40006700763, 6)
    expect(s2?.wavStartMs).toBeCloseTo(8831.541666666666 + 9311.541666666666, 6)
    // total as-played audio == manifest agent channel duration
    const total = (s2?.wavStartMs ?? 0) + (s2?.durationMs ?? 0)
    expect(total).toBeCloseTo(manifest.channels.agent.duration_ms, 3)
  })

  it('positions tool call/response markers at their audit timestamps', () => {
    expect(model.toolMarkers).toHaveLength(6)
    const calls = model.toolMarkers.filter((m) => m.kind === 'tool_call')
    expect(calls.map((m) => m.name)).toEqual([
      'verify_rider',
      'get_active_order',
      'request_helper_rider',
    ])
    expect(calls[0]?.busMs).toBeCloseTo(24232.206518994644, 6)
    expect(calls[1]?.busMs).toBeCloseTo(59637.46198300214, 6)
  })

  it("maps session.py's tool_call_cancellation events to tool_cancellation markers", () => {
    // session.py emits type='tool_call_cancellation' with the cancelled ids
    // in .payload — the old filter only knew 'tool_cancellation' and silently
    // dropped every real cancellation from the timeline.
    const m = buildTimeline(null, [], [
      {
        timestamp_ms: 1234,
        type: 'tool_call_cancellation',
        turn: 3,
        payload: { ids: ['fc-1', 'fc-2'] },
      },
    ])
    expect(m.toolMarkers).toHaveLength(1)
    expect(m.toolMarkers[0]?.kind).toBe('tool_cancellation')
    expect(m.toolMarkers[0]?.busMs).toBe(1234)
    expect(m.toolMarkers[0]?.turn).toBe(3)
    expect(m.toolMarkers[0]?.payload).toEqual({ ids: ['fc-1', 'fc-2'] })
  })

  it('keeps interruption markers even when they precede any agent playout segment', () => {
    // live-trial-5's interrupted events fire during user turn 3, before the
    // final agent segment begins — not attributable to a played turn.
    expect(model.interruptions).toHaveLength(3)
    expect(model.interruptions[0]?.busMs).toBeCloseTo(99960.00453199667, 6)
    expect(model.interruptions[0]?.segmentIndex).toBeNull()
  })

  it('tags audit-log server notices model_yield (nothing was cut from playout)', () => {
    // All three of live-trial-5's `interrupted` events come from the AUDIT
    // log — Live API interruption notices, not bus playout cuts.
    expect(model.interruptions.every((m) => m.kind === 'model_yield')).toBe(true)
  })

  it('pairs sim_brain_start/end into thinking spans', () => {
    expect(model.simBrain).toHaveLength(4)
    expect(model.simBrain[0]?.busStartMs).toBeCloseTo(198.92141899617855, 6)
    expect(model.simBrain[0]?.busEndMs).toBeCloseTo(1193.0052999960026, 6)
    expect(model.simBrain.every((s) => !s.timedOut)).toBe(true)
  })

  it('anchors simulator-scripted user text at the turn audio start, not brain time', () => {
    // No input transcriptions in this audit fixture, so the script is the
    // canonical text — still ONE row per utterance, at the speech start.
    const userRows = model.transcript.filter((t) => t.speaker === 'user')
    expect(userRows).toHaveLength(3)
    expect(userRows.every((t) => t.kind === 'sim-text')).toBe(true)
    // user_speech for turn 1 was emitted at 1193 ms; the audio starts at 8894.64
    expect(userRows[0]?.busMs).toBeCloseTo(8894.640029000584, 6)
    expect(userRows[0]?.text).toContain('Ravi Kumar')
  })
})

describe('bus ↔ agent-wav position mapping (click-to-seek)', () => {
  const model = buildTimeline(manifest, busEvents, auditToolEvents)

  it('maps a bus time inside a segment to the as-played wav offset', () => {
    // 1 s into agent segment 1 → wav offset = seg0 duration + 1000
    const busMs = 60953.55723099783 + 1000
    expect(agentWavMsAtBus(model.agentSegments, busMs)).toBeCloseTo(8831.541666666666 + 1000, 6)
  })

  it('returns null during agent silence (nothing to play on the agent lane)', () => {
    expect(agentWavMsAtBus(model.agentSegments, 40_000)).toBeNull()
  })

  it('round-trips wav → bus → wav', () => {
    const wavMs = 10_000 // inside segment 1
    const busMs = busMsAtAgentWav(model.agentSegments, wavMs)
    expect(busMs).not.toBeNull()
    expect(agentWavMsAtBus(model.agentSegments, busMs!)).toBeCloseTo(wavMs, 6)
  })
})

/**
 * Synthetic three-turn conversation exercising the transcript merge rules.
 * Bus turn 1: user 1000-3000, agent 4000-6000.
 * Bus turn 2: user 10000-12000, agent 14000-16000.
 * Bus turn 3: user 20000-22000, agent 24000-26000.
 * Live-API quirks reproduced from the real bundles: the model's own turn
 * counter (audit `turn`) disagrees with bus turn_index, one utterance is
 * split across several input_transcription events (live-trial-5 turn 3
 * arrived as four), and turn 2's input transcription only arrives AFTER
 * turn 3 already started (live-pert-combined pattern).
 */
function mergeFixture() {
  const bus: BusEvent[] = [
    { timestamp_ms: 200, type: 'user_speech', turn: 1, text: 'Hello there, agent!' },
    { timestamp_ms: 1000, type: 'user_speech_start', turn_index: 1, duration_ms: 2000 },
    { timestamp_ms: 3000, type: 'user_speech_end', turn_index: 1, sent_ms: 2000 },
    { timestamp_ms: 4000, type: 'agent_speech_start', turn_hint: 1 },
    { timestamp_ms: 6000, type: 'agent_speech_end', duration_ms: 2000 },
    {
      timestamp_ms: 8000,
      type: 'user_speech',
      turn: 2,
      text: 'Please move me to flight FL200 tomorrow.',
    },
    { timestamp_ms: 10_000, type: 'user_speech_start', turn_index: 2, duration_ms: 2000 },
    { timestamp_ms: 12_000, type: 'user_speech_end', turn_index: 2, sent_ms: 2000 },
    { timestamp_ms: 14_000, type: 'agent_speech_start', turn_hint: 5 },
    { timestamp_ms: 16_000, type: 'agent_speech_end', duration_ms: 2000 },
    { timestamp_ms: 18_000, type: 'user_speech', turn: 3, text: 'Thanks, goodbye!' },
    { timestamp_ms: 20_000, type: 'user_speech_start', turn_index: 3, duration_ms: 2000 },
    { timestamp_ms: 22_000, type: 'user_speech_end', turn_index: 3, sent_ms: 2000 },
    { timestamp_ms: 24_000, type: 'agent_speech_start', turn_hint: 7 },
    { timestamp_ms: 26_000, type: 'agent_speech_end', duration_ms: 2000 },
  ]
  const audit: BusEvent[] = [
    // turn 1 heard-transcription split across two events; model calls it turn 0.
    { timestamp_ms: 3100, type: 'input_transcription', turn: 0, text: 'Hello there,' },
    { timestamp_ms: 3200, type: 'input_transcription', turn: 0, text: 'agent.' },
    { timestamp_ms: 3900, type: 'output_transcription', turn: 1, text: 'Hi.' },
    { timestamp_ms: 4100, type: 'output_transcription', turn: 1, text: ' How can I help?' },
    { timestamp_ms: 13_900, type: 'output_transcription', turn: 5, text: 'Done,' },
    { timestamp_ms: 14_200, type: 'output_transcription', turn: 5, text: ' you are on FL200.' },
    // turn 2's transcription lags a whole turn: it arrives at 20_500, after
    // user turn 3 started. Timestamp alone would file it under turn 3;
    // similarity to the turn-2 script must route it to turn 2.
    {
      timestamp_ms: 20_500,
      type: 'input_transcription',
      turn: 4,
      text: 'Please move me to flight FL 200 tomorrow',
    },
    { timestamp_ms: 22_400, type: 'input_transcription', turn: 6, text: 'Thanks goodbye' },
    { timestamp_ms: 23_900, type: 'output_transcription', turn: 7, text: 'Bye!' },
  ]
  return buildTimeline(null, bus, audit)
}

describe('transcript merge — one row per utterance (complaint: triple rows)', () => {
  const model = mergeFixture()
  const users = model.transcript.filter((t) => t.speaker === 'user')
  const agents = model.transcript.filter((t) => t.speaker === 'agent')

  it('emits exactly one user row and one agent row per conversation turn', () => {
    expect(model.transcript).toHaveLength(6)
    expect(users).toHaveLength(3)
    expect(agents).toHaveLength(3)
  })

  it('prefers the heard transcription, anchored at user_speech_start bus time', () => {
    expect(users[0]?.kind).toBe('heard')
    expect(users[0]?.busMs).toBe(1000) // NOT 3100 (transcription arrival)
    expect(users[0]?.text).toBe('Hello there, agent.') // split events merged
  })

  it('assigns a lagging transcription to its true turn by script similarity', () => {
    // Arrived at 20_500 (inside turn 3) but reads like the turn-2 script.
    expect(users[1]?.kind).toBe('heard')
    expect(users[1]?.busMs).toBe(10_000)
    expect(users[1]?.text).toBe('Please move me to flight FL 200 tomorrow')
    // ...and turn 3 still gets its own transcription.
    expect(users[2]?.text).toBe('Thanks goodbye')
  })

  it('attaches the script only when it materially differs (normalized)', () => {
    // turn 1: "Hello there, agent!" vs "Hello there, agent." — punctuation only
    expect(users[0]?.scriptText).toBeNull()
    // turn 2: "FL200" vs "FL 200" tokenize differently → material difference
    expect(users[1]?.scriptText).toBe('Please move me to flight FL200 tomorrow.')
    // turn 3: "Thanks, goodbye!" vs "Thanks goodbye" — punctuation only
    expect(users[2]?.scriptText).toBeNull()
  })

  it('numbers user and agent rows on the single user-turn scheme', () => {
    expect(users.map((t) => t.turn)).toEqual([1, 2, 3])
    // audit called them turns 1, 5 and 7; unified numbering follows the
    // user utterance each response answers.
    expect(agents.map((t) => t.turn)).toEqual([1, 2, 3])
  })

  it('anchors agent rows at their playout segment start', () => {
    expect(agents[0]?.busMs).toBe(4000)
    expect(agents[1]?.busMs).toBe(14_000) // chunks began streaming at 13_900
    expect(agents[2]?.busMs).toBe(24_000)
    expect(agents.map((t) => t.text)).toEqual([
      'Hi. How can I help?',
      'Done, you are on FL200.',
      'Bye!',
    ])
  })

  it('keeps rows ordered by bus time for click-to-seek', () => {
    const times = model.transcript.map((t) => t.busMs)
    expect([...times].sort((a, b) => a - b)).toEqual(times)
  })
})

/**
 * Barge-in bookkeeping — modeled on the REAL noise-cafe-10db trial
 * (run-2026-07-15-093836-16r…-t0): an agent_speech_start at 256.59 s was cut
 * by a bus `interrupted` event 8 ms later (played_ms 0), so it has NO
 * agent_speech_end. Naive start/end zipping mispairs every later utterance
 * and paints an impossible 11.5 s overlap; the corrected mapper must close
 * the utterance at start + played_ms and keep all segments serial.
 */
describe('agent segments across a barge-in (interrupted utterance has no speech_end)', () => {
  const manifest: TrialManifest = {
    channels: {
      user: { filename: 'user.wav', sample_rate: 16000, duration_ms: 0, markers: [] },
      agent: {
        filename: 'agent.wav',
        sample_rate: 24000,
        duration_ms: 13751.54 + 11471.54 + 14751.54,
        // recorder tuple form: pinned right after the flush wrote 0 played ms
        markers: [[13751.54, 'flush']],
      },
    },
    events: { filename: 'bus_events.jsonl', count: 0 },
    bus_time_ms_at_close: 334933,
  }
  const bus: BusEvent[] = [
    { timestamp_ms: 215100, type: 'agent_speech_start', turn_hint: 22 },
    { timestamp_ms: 228851, type: 'agent_speech_end', duration_ms: 13751.54, starved_ms: 0 },
    { timestamp_ms: 256591, type: 'agent_speech_start', turn_hint: 23 },
    { timestamp_ms: 256599.5, type: 'interrupted', played_ms: 0, unplayed_ms: 9911.54 },
    { timestamp_ms: 286300, type: 'agent_speech_start', turn_hint: 38 },
    { timestamp_ms: 297771.5, type: 'agent_speech_end', duration_ms: 11471.54, starved_ms: 0 },
    { timestamp_ms: 309700, type: 'agent_speech_start', turn_hint: 39 },
    { timestamp_ms: 324451.5, type: 'agent_speech_end', duration_ms: 14751.54, starved_ms: 0 },
  ]
  const model = buildTimeline(manifest, bus, [])

  it('closes the interrupted utterance at start + played_ms instead of dropping or mispairing it', () => {
    expect(model.agentSegments).toHaveLength(4)
    const cut = model.agentSegments[1]!
    expect(cut.turnHint).toBe(23)
    expect(cut.busStartMs).toBe(256591)
    expect(cut.busEndMs).toBe(256591) // played 0 ms: nothing audible, nothing painted
    expect(cut.durationMs).toBe(0)
  })

  it('never produces overlapping segments (a serial playout queue cannot overlap itself)', () => {
    for (let i = 0; i + 1 < model.agentSegments.length; i++) {
      expect(model.agentSegments[i]!.busEndMs).toBeLessThanOrEqual(
        model.agentSegments[i + 1]!.busStartMs,
      )
    }
  })

  it('keeps post-barge-in extents at their true as-played positions', () => {
    const [, , s38, s39] = model.agentSegments
    expect(s38?.busStartMs).toBe(286300)
    expect(s38?.busEndMs).toBeCloseTo(286300 + 11471.54, 6)
    expect(s39?.busStartMs).toBe(309700)
    expect(s39?.busEndMs).toBeCloseTo(309700 + 14751.54, 6)
  })

  it('pins post-flush wav offsets to the manifest flush marker', () => {
    const [, , s38, s39] = model.agentSegments
    expect(s38?.wavStartMs).toBeCloseTo(13751.54, 6)
    expect(s39?.wavStartMs).toBeCloseTo(13751.54 + 11471.54, 6)
    const total = (s39?.wavStartMs ?? 0) + (s39?.durationMs ?? 0)
    expect(total).toBeCloseTo(manifest.channels.agent.duration_ms, 3)
  })

  it('attributes the interruption to the cut segment (event stamps trail the cut)', () => {
    const intr = model.interruptions.find((m) => m.busMs === 256599.5)
    expect(intr?.kind).toBe('caller_bargein') // bus event = playout cut
    expect(intr?.segmentIndex).toBe(1)
    expect(intr?.playedMs).toBe(0)
    expect(intr?.unplayedMs).toBeCloseTo(9911.54, 6)
    expect(model.agentSegments[1]?.interruption).toBe(intr)
  })
})

describe('agent segments — barge-in with a partially played utterance', () => {
  // The recorder writes the played prefix to agent.wav, then pins a flush
  // marker; the marker (13005) — not cumulative bookkeeping (10000 + 2990) —
  // is the true offset of the next utterance's audio.
  const manifest: TrialManifest = {
    channels: {
      user: { filename: 'user.wav', sample_rate: 16000, duration_ms: 0, markers: [] },
      agent: {
        filename: 'agent.wav',
        sample_rate: 24000,
        duration_ms: 24005,
        markers: [{ wav_ms: 13005, label: 'flush' }], // legacy object form
      },
    },
    events: { filename: 'bus_events.jsonl', count: 0 },
    bus_time_ms_at_close: 60000,
  }
  const bus: BusEvent[] = [
    { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
    { timestamp_ms: 11000, type: 'agent_speech_end', duration_ms: 10000, starved_ms: 0 },
    { timestamp_ms: 20000, type: 'agent_speech_start', turn_hint: 2 },
    { timestamp_ms: 23000, type: 'interrupted', played_ms: 2990, unplayed_ms: 7000 },
    { timestamp_ms: 30000, type: 'agent_speech_start', turn_hint: 3 },
    { timestamp_ms: 41000, type: 'agent_speech_end', duration_ms: 11000, starved_ms: 0 },
  ]
  const model = buildTimeline(manifest, bus, [])

  it('paints and plays exactly the heard prefix of the cut utterance', () => {
    const cut = model.agentSegments[1]!
    expect(cut.busStartMs).toBe(20000)
    expect(cut.busEndMs).toBe(22990)
    expect(cut.durationMs).toBe(2990)
    expect(cut.wavStartMs).toBe(10000)
  })

  it('uses the flush marker, not cumulative durations, for the next wav offset', () => {
    expect(model.agentSegments[2]?.wavStartMs).toBe(13005)
  })

  it('attaches the interruption with its unplayed tail', () => {
    expect(model.agentSegments[1]?.interruption?.unplayedMs).toBe(7000)
  })
})

/**
 * Two different events share the `interrupted` type name and used to render
 * as ONE red triangle (real user confusion): a bus event is a scripted
 * caller barge-in (playout was cut), an audit-log event is a Live API server
 * notice (the model yielded — its early answer was cancelled, nothing was
 * cut from the played audio). Markers must be kind-tagged, and a server
 * notice within ~1 s of a bus cut is the same barge-in seen from the other
 * side — one caller_bargein marker, not two markers.
 */
describe('interruption kinds — caller barge-ins vs model-yield notices', () => {
  const bus: BusEvent[] = [
    { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
    { timestamp_ms: 4000, type: 'interrupted', played_ms: 3000, unplayed_ms: 5000 },
    { timestamp_ms: 10_000, type: 'agent_speech_start', turn_hint: 2 },
    { timestamp_ms: 14_000, type: 'agent_speech_end', duration_ms: 4000 },
  ]
  const audit: BusEvent[] = [
    // Server-side echo of the 4000 ms barge-in, stamped 400 ms later.
    { timestamp_ms: 4400, type: 'interrupted', turn: 3 },
    // Standalone notice mid-answer: noise made the model think the caller
    // was talking; its early answer was cancelled. No playout cut.
    { timestamp_ms: 12_000, type: 'interrupted', turn: 5 },
  ]
  const model = buildTimeline(null, bus, audit)

  it('dedupes a server notice within 1 s of a bus cut into ONE caller_bargein', () => {
    expect(model.interruptions).toHaveLength(2)
    const [cut] = model.interruptions
    expect(cut?.kind).toBe('caller_bargein')
    expect(cut?.busMs).toBe(4000)
    expect(cut?.playedMs).toBe(3000)
    expect(cut?.unplayedMs).toBe(5000)
    expect(cut?.segmentIndex).toBe(0)
  })

  it('keeps a standalone server notice as a model_yield marker', () => {
    const [, notice] = model.interruptions
    expect(notice?.kind).toBe('model_yield')
    expect(notice?.busMs).toBe(12_000)
  })

  it('never attaches model_yield to a segment — no false unplayed hatching', () => {
    // The 12 s notice falls INSIDE agent segment 1, but nothing was cut from
    // the played audio, so it must not shade an "unplayed" tail.
    const [, notice] = model.interruptions
    expect(notice?.segmentIndex).toBeNull()
    expect(notice?.playedMs).toBeNull()
    expect(notice?.unplayedMs).toBeNull()
    expect(model.agentSegments[1]?.interruption).toBeNull()
  })

  it('keeps markers sorted by bus time after merging both sources', () => {
    const times = model.interruptions.map((m) => m.busMs)
    expect([...times].sort((a, b) => a - b)).toEqual(times)
  })

  it('does NOT dedupe a notice more than 1 s away from any cut (noisy trial)', () => {
    const far = buildTimeline(null, bus, [
      { timestamp_ms: 5100, type: 'interrupted', turn: 4 }, // 1100 ms after the cut
    ])
    expect(far.interruptions).toHaveLength(2)
    expect(far.interruptions.map((m) => m.kind)).toEqual(['caller_bargein', 'model_yield'])
  })

  it('tags every marker model_yield in noisy trials with no barge-in condition', () => {
    const noisy = buildTimeline(
      null,
      [
        { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
        { timestamp_ms: 5000, type: 'agent_speech_end', duration_ms: 4000 },
      ],
      [
        { timestamp_ms: 2000, type: 'interrupted', turn: 1 },
        { timestamp_ms: 2100, type: 'interrupted', turn: 2 },
        { timestamp_ms: 7000, type: 'interrupted', turn: 3 },
      ],
    )
    // Nearby notices are all genuine yields (dedupe is only vs bus cuts).
    expect(noisy.interruptions).toHaveLength(3)
    expect(noisy.interruptions.every((m) => m.kind === 'model_yield')).toBe(true)
  })
})

describe('agent segments — starvation and malformed inputs', () => {
  it('subtracts starved_ms when the extent must come from the end timestamp', () => {
    // agent_speech_end timestamps ride out jitter-buffer starvation; without
    // duration_ms the played extent is timestamp - start - starved_ms (=10000),
    // and busEndMs = busStart + played(10000) + starved(2000) = 12000.
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 12000, type: 'agent_speech_end', starved_ms: 2000 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.agentSegments[0]?.busEndMs).toBe(12000) // played(10000) + starved(2000)
    expect(model.agentSegments[0]?.durationMs).toBe(10000)
    expect(model.agentSegments[0]?.starvedMs).toBe(2000)
  })

  it('keeps duration_ms (already starvation-free) authoritative when present', () => {
    // busEndMs = busStart + played(10000) + starved(2000) = 12000
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 12000, type: 'agent_speech_end', duration_ms: 10000, starved_ms: 2000 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.agentSegments[0]?.busEndMs).toBe(12000)
    expect(model.agentSegments[0]?.starvedMs).toBe(2000)
  })

  it('clamps overlapping raw events into non-overlapping corrected segments', () => {
    // Malformed: the first end claims 8 s of audio but the next utterance
    // starts 6 s in. The painted/played extent is clamped; the next
    // utterance's wav offset still honors the full 8 s written to the WAV.
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 6000, type: 'agent_speech_end', duration_ms: 8000 },
      { timestamp_ms: 6000, type: 'agent_speech_start' },
      { timestamp_ms: 9000, type: 'agent_speech_end', duration_ms: 3000 },
    ]
    const model = buildTimeline(null, bus, [])
    const [a, b] = model.agentSegments
    expect(a?.busEndMs).toBe(6000)
    expect(a?.durationMs).toBe(6000)
    expect(b?.busStartMs).toBe(6000)
    expect(b?.wavStartMs).toBe(8000) // full as-written wav bookkeeping
  })

  it('closes a dangling start (lost end/interrupted event) without consuming wav audio', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start', turn_hint: 1 },
      { timestamp_ms: 5000, type: 'agent_speech_start', turn_hint: 2 },
      { timestamp_ms: 9000, type: 'agent_speech_end', duration_ms: 4000 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.agentSegments).toHaveLength(2)
    expect(model.agentSegments[0]?.durationMs).toBe(0)
    expect(model.agentSegments[1]?.busStartMs).toBe(5000)
    expect(model.agentSegments[1]?.wavStartMs).toBe(0)
  })

  it('ignores interrupted events with no open utterance', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 2000, type: 'agent_speech_end', duration_ms: 2000 },
      { timestamp_ms: 3000, type: 'interrupted', played_ms: 0, unplayed_ms: 0 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.agentSegments).toHaveLength(1)
  })

  it('consumes the flush marker of a pending-less interrupted so later flushes stay paired', () => {
    // A flush can cut audio that was buffered but NEVER started playing
    // (jitter gate still holding): the recorder pins a flush marker for that
    // interrupted event too (the tap subscribes to every tee interrupted
    // event), but there is no agent_speech_start, hence no pending segment.
    // The mapper must still consume flushMarks[0] there — otherwise the
    // SECOND interrupted event pairs with the FIRST flush position and every
    // later utterance's audio plays from the wrong wav offset.
    const manifest: TrialManifest = {
      channels: {
        user: { filename: 'user.wav', sample_rate: 16000, duration_ms: 20000, markers: [] },
        agent: {
          filename: 'agent.wav',
          sample_rate: 24000,
          duration_ms: 20000,
          // flush 1: pending-less cut pinned at 0 ms; flush 2: real barge-in
          // pinned at 4200 ms (3000 played + 1200 of decay/rounding tail).
          markers: [
            [0, 'flush'],
            [4200, 'flush'],
          ],
        },
      },
      events: { filename: 'bus_events.jsonl', count: 0 },
      bus_time_ms_at_close: 20000,
    }
    const bus: BusEvent[] = [
      // Cut of never-started buffered audio: no agent_speech_start before it.
      { timestamp_ms: 500, type: 'interrupted', played_ms: 0, unplayed_ms: 800 },
      { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
      { timestamp_ms: 4000, type: 'interrupted', played_ms: 3000, unplayed_ms: 2000 },
      { timestamp_ms: 6000, type: 'agent_speech_start', turn_hint: 2 },
      { timestamp_ms: 9000, type: 'agent_speech_end', duration_ms: 3000, starved_ms: 0 },
    ]
    const model = buildTimeline(manifest, bus, [])
    expect(model.agentSegments).toHaveLength(2)
    // Utterance 2 must start at the SECOND flush position (4200), not the
    // first (0): the pending-less interrupted consumed flushMarks[0].
    expect(model.agentSegments[1]?.wavStartMs).toBe(4200)
  })

  it('accounts refilled underruns on an interrupted utterance (WAV holds played + starved)', () => {
    // An underrun that refilled BEFORE the cut was gap-filled into agent.wav;
    // the extent and the next utterance's wav offset must include it, exactly
    // like the agent_speech_end path.
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start', turn_hint: 1 },
      { timestamp_ms: 1500, type: 'underrun', starved_ms: 500 }, // silence [1000, 1500]
      { timestamp_ms: 3000, type: 'interrupted', played_ms: 2500, unplayed_ms: 700 },
      { timestamp_ms: 5000, type: 'agent_speech_start', turn_hint: 2 },
      { timestamp_ms: 7000, type: 'agent_speech_end', duration_ms: 2000, starved_ms: 0 },
    ]
    const model = buildTimeline(null, bus, [])
    const [cut, next] = model.agentSegments
    expect(cut?.starvedMs).toBe(500)
    expect(cut?.starvedSpans).toEqual([{ startMs: 1000, durMs: 500 }])
    expect(cut?.busEndMs).toBe(3000) // 2500 played + 500 starved
    // No flush marker in this bundle → cumulative bookkeeping must advance by
    // played + starved (the WAV contains the gap-filled silence).
    expect(next?.wavStartMs).toBe(3000)
  })

  it('subtracts accumulated starvation from the timestamp-derived played fallback', () => {
    // No played_ms on the interrupted event: the timestamp rides out the
    // starvation gap, so played = ts - start - starved.
    const bus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 1500, type: 'underrun', starved_ms: 500 },
      { timestamp_ms: 3000, type: 'interrupted' },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.agentSegments[0]?.durationMs).toBe(2500) // 3000 - 0 - 500 starved
    expect(model.agentSegments[0]?.busEndMs).toBe(3000) // played + starved rides to the cut stamp
    expect(model.agentSegments[0]?.starvedMs).toBe(500)
  })
})

describe('normalizeUtterance', () => {
  it('ignores case, punctuation and whitespace', () => {
    expect(normalizeUtterance('Hello,   THERE — agent!')).toBe('hello there agent')
  })

  it('treats spelled-out codes as their compact form', () => {
    expect(normalizeUtterance('Q-F-7-H-K-2')).toBe('qf7hk2')
    expect(normalizeUtterance('The 15:40 flight')).toBe('the 1540 flight')
  })
})

describe('parseJsonl', () => {
  it('parses line-delimited events and tolerates a torn tail line', () => {
    const events = parseJsonl(
      '{"timestamp_ms":1,"type":"a"}\n{"timestamp_ms":2,"type":"b"}\n{"timestamp_ms":3,"ty',
    )
    expect(events.map((e) => e.type)).toEqual(['a', 'b'])
  })
})

// ---------------------------------------------------------------------------
// Task 4: playout starvation — underruns accumulate into starvedSpans and
// painted/played extent equals played_ms + Σstarved_ms.
// ---------------------------------------------------------------------------

describe('agent segment starvation — underruns accumulate into starvedSpans', () => {
  // Single-underrun: 1400 ms of audio played, 300 ms starvation gap, then
  // speech ends. Total audible span = 1700 ms.
  const bus: BusEvent[] = [
    { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
    { timestamp_ms: 1400, type: 'underrun', starved_ms: 300 },
    { timestamp_ms: 2700, type: 'agent_speech_end', duration_ms: 1400, starved_ms: 300 },
  ]
  const model = buildTimeline(null, bus, [])

  it('agent segment extent includes starvation and exposes starved spans', () => {
    const seg = model.agentSegments[0]!
    expect(seg.busEndMs - seg.busStartMs).toBe(1700) // 1400 played + 300 starved
    // underrun fires at refill time (1400); silence occupied [1400-300, 1400] = [1100, 1400]
    expect(seg.starvedSpans).toEqual([{ startMs: 1100, durMs: 300 }])
  })

  it('advances wavCursor by played_ms + starved_ms (agent.wav gap-fills starvation silence)', () => {
    // Second utterance's wavStartMs must equal 1400 (played) + 300 (starved) = 1700
    const twoUtterances: BusEvent[] = [
      { timestamp_ms: 1000, type: 'agent_speech_start', turn_hint: 1 },
      { timestamp_ms: 1400, type: 'underrun', starved_ms: 300 },
      { timestamp_ms: 2700, type: 'agent_speech_end', duration_ms: 1400, starved_ms: 300 },
      { timestamp_ms: 3000, type: 'agent_speech_start', turn_hint: 2 },
      { timestamp_ms: 5000, type: 'agent_speech_end', duration_ms: 2000, starved_ms: 0 },
    ]
    const m2 = buildTimeline(null, twoUtterances, [])
    expect(m2.agentSegments[1]?.wavStartMs).toBe(1700) // 1400 played + 300 starved
  })

  it('accumulates multiple underruns into multiple starvedSpans', () => {
    // underrun at ts=500 with gap=100: silence was [400, 500]
    // underrun at ts=1200 with gap=200: silence was [1000, 1200]
    const multi: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 500, type: 'underrun', starved_ms: 100 },
      { timestamp_ms: 1200, type: 'underrun', starved_ms: 200 },
      { timestamp_ms: 3000, type: 'agent_speech_end', duration_ms: 2700, starved_ms: 300 },
    ]
    const m = buildTimeline(null, multi, [])
    expect(m.agentSegments[0]?.starvedSpans).toEqual([
      { startMs: 400, durMs: 100 }, // ts(500) - gap(100)
      { startMs: 1000, durMs: 200 }, // ts(1200) - gap(200)
    ])
    expect(m.agentSegments[0]?.busEndMs).toBe(3000) // 0 + 2700 + 300
  })

  it('interrupted segments get an empty starvedSpans array', () => {
    const cutBus: BusEvent[] = [
      { timestamp_ms: 0, type: 'agent_speech_start' },
      { timestamp_ms: 2000, type: 'interrupted', played_ms: 2000, unplayed_ms: 500 },
    ]
    const m = buildTimeline(null, cutBus, [])
    expect(m.agentSegments[0]?.starvedSpans).toEqual([])
  })
})

// ---------------------------------------------------------------------------
// Task 2: interruption provenance + cause-based classification
// ---------------------------------------------------------------------------

describe('interruption classification from cause field', () => {
  /** Thin wrapper tagging an event for the bus or audit stream. */
  type Tagged = { stream: 'bus' | 'audit'; event: BusEvent }

  /** Build a bus `interrupted` event, optionally with a Task-1 `cause` field. */
  function busInterrupted(opts: {
    busMs: number
    cause?: string
    played_ms?: number
    unplayed_ms?: number
  }): Tagged {
    const event: BusEvent = {
      timestamp_ms: opts.busMs,
      type: 'interrupted',
      ...(opts.cause !== undefined ? { cause: opts.cause } : {}),
      ...(opts.played_ms !== undefined ? { played_ms: opts.played_ms } : {}),
      ...(opts.unplayed_ms !== undefined ? { unplayed_ms: opts.unplayed_ms } : {}),
    }
    return { stream: 'bus', event }
  }

  /** Build an arbitrary audit-stream event. */
  function auditEvent(opts: { type: string; busMs: number }): Tagged {
    return { stream: 'audit', event: { timestamp_ms: opts.busMs, type: opts.type } }
  }

  /** Build an audit-stream `interrupted` notice (Live API server yield). */
  function auditInterrupted(opts: { busMs: number }): Tagged {
    return { stream: 'audit', event: { timestamp_ms: opts.busMs, type: 'interrupted' } }
  }

  /** Split tagged events into (manifest=null, busEvents, auditEvents) for buildTimeline. */
  function mkEvents(tagged: Tagged[]): [null, BusEvent[], BusEvent[]] {
    const bus = tagged.filter((t) => t.stream === 'bus').map((t) => t.event)
    const audit = tagged.filter((t) => t.stream === 'audit').map((t) => t.event)
    return [null, bus, audit]
  }

  it('classifies cause=server_yield with no committed barge-in as model_yield', () => {
    const t = buildTimeline(
      ...mkEvents([busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 })]),
    )
    expect(t.interruptions).toHaveLength(1)
    expect(t.interruptions[0]?.kind).toBe('model_yield')
    expect(t.interruptions[0]?.provenance).toBe('cause')
  })

  it('classifies cause=server_yield during a committed barge-in window as caller_bargein', () => {
    // simulator_barge_in_trigger audit event within 2000 ms before the cut
    const t = buildTimeline(
      ...mkEvents([
        auditEvent({ type: 'simulator_barge_in_trigger', busMs: 4500 }),
        busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
      ]),
    )
    expect(t.interruptions[0]?.kind).toBe('caller_bargein')
    expect(t.interruptions[0]?.provenance).toBe('cause')
  })

  it('finds the barge-in trigger on the BUS stream (where the worker actually emits it)', () => {
    // worker.py emits simulator_barge_in_trigger via the tee sink →
    // recorder.events → bus_events.jsonl. A server_yield cut inside the
    // 2000 ms window after a BUS-stream trigger is a caller barge-in, not
    // a spontaneous model yield.
    const t = buildTimeline(
      null,
      [
        { timestamp_ms: 4500, type: 'simulator_barge_in_trigger' },
        {
          timestamp_ms: 5000,
          type: 'interrupted',
          cause: 'server_yield',
          played_ms: 800,
          unplayed_ms: 400,
        },
      ],
      [],
    )
    expect(t.interruptions).toHaveLength(1)
    expect(t.interruptions[0]?.kind).toBe('caller_bargein')
    expect(t.interruptions[0]?.provenance).toBe('cause')
  })

  it('ignores a bus trigger outside the 2000 ms lookback (or after the cut)', () => {
    const before = buildTimeline(
      null,
      [
        { timestamp_ms: 2500, type: 'simulator_barge_in_trigger' }, // 2500 ms before — too old
        { timestamp_ms: 5000, type: 'interrupted', cause: 'server_yield' },
      ],
      [],
    )
    expect(before.interruptions[0]?.kind).toBe('model_yield')
    const after = buildTimeline(
      null,
      [
        { timestamp_ms: 5000, type: 'interrupted', cause: 'server_yield' },
        { timestamp_ms: 5200, type: 'simulator_barge_in_trigger' }, // after the cut
      ],
      [],
    )
    expect(after.interruptions[0]?.kind).toBe('model_yield')
  })

  it('classifies bench causes as bench_cut', () => {
    for (const cause of ['bench_deadline', 'bench_bargein_backstop']) {
      const t = buildTimeline(...mkEvents([busInterrupted({ busMs: 5000, cause })]))
      expect(t.interruptions[0]?.kind).toBe('bench_cut')
      expect(t.interruptions[0]?.provenance).toBe('cause')
    }
  })

  it('legacy bundles (no cause) keep the old heuristic and mark provenance=heuristic', () => {
    const t = buildTimeline(...mkEvents([busInterrupted({ busMs: 5000 })]))
    expect(t.interruptions[0]?.kind).toBe('caller_bargein') // old behavior preserved
    expect(t.interruptions[0]?.provenance).toBe('heuristic')
  })

  it('does NOT suppress a model_yield near a bench_cut (dedupe removed for caused events)', () => {
    const t = buildTimeline(
      ...mkEvents([
        busInterrupted({ busMs: 5000, cause: 'bench_deadline' }),
        auditInterrupted({ busMs: 5200 }), // Live API notice 200 ms later
      ]),
    )
    // bench_cut from the bus event, model_yield from the audit notice — both kept
    expect(t.interruptions.map((i) => i.kind).sort()).toEqual(['bench_cut', 'model_yield'])
  })

  // I3: server_yield co-emits both a bus interrupted and an audit interrupted
  // on the same flush — the audit notice must be deduped to ONE marker total.
  it('dedupes audit notice near server_yield-derived caller_bargein → ONE marker', () => {
    // server_yield + committed barge-in trigger → caller_bargein (cause-provenance)
    // session.py also emits an audit interrupted notice on the same flush.
    const t = buildTimeline(
      ...mkEvents([
        auditEvent({ type: 'simulator_barge_in_trigger', busMs: 4500 }),
        busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
        auditInterrupted({ busMs: 5050 }), // co-emitted audit notice within dedupe window
      ]),
    )
    // Only ONE marker: the caller_bargein from the bus event.
    expect(t.interruptions).toHaveLength(1)
    expect(t.interruptions[0]?.kind).toBe('caller_bargein')
    expect(t.interruptions[0]?.provenance).toBe('cause')
  })

  it('dedupes audit notice near server_yield-derived model_yield → ONE marker', () => {
    // server_yield with no committed barge-in trigger → model_yield (cause-provenance)
    // session.py also emits an audit interrupted notice on the same flush.
    const t = buildTimeline(
      ...mkEvents([
        busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
        auditInterrupted({ busMs: 5050 }), // co-emitted audit notice within dedupe window
      ]),
    )
    // Only ONE marker: the model_yield from the bus event.
    expect(t.interruptions).toHaveLength(1)
    expect(t.interruptions[0]?.kind).toBe('model_yield')
    expect(t.interruptions[0]?.provenance).toBe('cause')
  })

  it('keeps an audit notice that is OUTSIDE the dedupe window of a server_yield marker', () => {
    // An audit notice more than INTERRUPT_DEDUPE_WINDOW_MS (1000 ms) away is a
    // genuinely independent server observation and must NOT be deduped.
    const t = buildTimeline(
      ...mkEvents([
        busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
        auditInterrupted({ busMs: 7000 }), // 2000 ms away — independent notice
      ]),
    )
    expect(t.interruptions).toHaveLength(2)
    expect(t.interruptions.map((i) => i.kind).sort()).toEqual(['model_yield', 'model_yield'])
  })
})

// ---------------------------------------------------------------------------
// Task 3: formatVersion + timelineOriginMs on TimelineModel
// ---------------------------------------------------------------------------

describe('buildTimeline — formatVersion and timelineOriginMs', () => {
  const baseChannels = {
    user: { filename: 'u.wav', sample_rate: 16000, duration_ms: 0, markers: [] },
    agent: { filename: 'a.wav', sample_rate: 24000, duration_ms: 0, markers: [] },
  }

  it('reads format_version=2 and timeline_origin_ms from a v2 manifest', () => {
    const m = buildTimeline(
      {
        format_version: 2,
        channels: {
          user: { ...baseChannels.user, timeline_origin_ms: 5000 },
          agent: baseChannels.agent,
        },
        events: { filename: 'bus_events.jsonl', count: 0 },
        bus_time_ms_at_close: 10000,
      },
      [],
      [],
    )
    expect(m.formatVersion).toBe(2)
    expect(m.timelineOriginMs).toBe(5000)
  })

  it('reads format_version=3 manifests (v0.9.0 mono master + extra channels)', () => {
    const m = buildTimeline(
      {
        format_version: 3,
        channels: {
          user: { ...baseChannels.user, timeline_origin_ms: 5000 },
          agent: baseChannels.agent,
          conversation: { filename: 'conversation.wav', sample_rate: 24000, duration_ms: 9000, channels: 1 },
          agent_heard: { ...baseChannels.agent, filename: 'agent_heard.wav' },
          user_dry: { ...baseChannels.user, filename: 'user_dry.wav' },
        },
        events: { filename: 'bus_events.jsonl', count: 0 },
        bus_time_ms_at_close: 10000,
      } as never,
      [],
      [],
    )
    // v3 must be treated as modern (>= 2), not legacy.
    expect(m.formatVersion).toBe(3)
    expect(m.timelineOriginMs).toBe(5000)
  })

  it('sets formatVersion=null and timelineOriginMs=null for a legacy manifest without format_version', () => {
    const m = buildTimeline(
      {
        channels: baseChannels,
        events: { filename: 'bus_events.jsonl', count: 0 },
        bus_time_ms_at_close: 10000,
      },
      [],
      [],
    )
    expect(m.formatVersion).toBeNull()
    expect(m.timelineOriginMs).toBeNull()
  })

  it('sets formatVersion=null and timelineOriginMs=null when manifest is null', () => {
    const m = buildTimeline(null, [], [])
    expect(m.formatVersion).toBeNull()
    expect(m.timelineOriginMs).toBeNull()
  })

  it('does not affect any field on the live-trial-5 fixture (format_version absent)', () => {
    // Existing fixture has no format_version — legacy semantics must hold.
    const m = buildTimeline(manifest, busEvents, auditToolEvents)
    expect(m.formatVersion).toBeNull()
    // No timeline_origin_ms in the fixture manifest → null (not 0).
    expect(m.timelineOriginMs).toBeNull()
    // userAlignment is undefined until Task 5 populates it.
    expect(m.userAlignment).toBeUndefined()
  })
})

// ---------------------------------------------------------------------------
// Task 5: uplink receipt honesty — uplink_delivery_unconfirmed spans
// ---------------------------------------------------------------------------

describe('buildTimeline — uplink_delivery_unconfirmed spans', () => {
  it('collects a single event into unconfirmedSpans (startMs = timestamp_ms, durMs = duration_ms)', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 1000, type: 'uplink_delivery_unconfirmed', duration_ms: 60, chunks: 3 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.unconfirmedSpans).toHaveLength(1)
    expect(model.unconfirmedSpans[0]).toEqual({ startMs: 1000, durMs: 60 })
  })

  it('collects multiple events and preserves order (bus is sorted)', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 500, type: 'uplink_delivery_unconfirmed', duration_ms: 40, chunks: 2 },
      { timestamp_ms: 2000, type: 'uplink_delivery_unconfirmed', duration_ms: 60, chunks: 3 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.unconfirmedSpans).toHaveLength(2)
    expect(model.unconfirmedSpans[0]).toEqual({ startMs: 500, durMs: 40 })
    expect(model.unconfirmedSpans[1]).toEqual({ startMs: 2000, durMs: 60 })
  })

  it('returns an empty array when no uplink_delivery_unconfirmed events exist', () => {
    const model = buildTimeline(null, [], [])
    expect(model.unconfirmedSpans).toEqual([])
  })

  it('ignores events with missing or non-numeric duration_ms gracefully', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 100, type: 'uplink_delivery_unconfirmed', chunks: 1 }, // no duration_ms
      { timestamp_ms: 200, type: 'uplink_delivery_unconfirmed', duration_ms: 20, chunks: 1 },
    ]
    const model = buildTimeline(null, bus, [])
    // The event with missing duration_ms gets durMs: 0 (graceful fallback)
    expect(model.unconfirmedSpans).toHaveLength(2)
    expect(model.unconfirmedSpans[0]).toEqual({ startMs: 100, durMs: 0 })
    expect(model.unconfirmedSpans[1]).toEqual({ startMs: 200, durMs: 20 })
  })

  it('does not affect other model fields (userSegments, agentSegments unchanged)', () => {
    const bus: BusEvent[] = [
      { timestamp_ms: 1000, type: 'uplink_delivery_unconfirmed', duration_ms: 60, chunks: 3 },
      { timestamp_ms: 500, type: 'user_speech_start', turn_index: 1, duration_ms: 2000 },
      { timestamp_ms: 2500, type: 'user_speech_end', turn_index: 1, sent_ms: 2000 },
    ]
    const model = buildTimeline(null, bus, [])
    expect(model.unconfirmedSpans).toHaveLength(1)
    expect(model.userSegments).toHaveLength(1)
  })
})
