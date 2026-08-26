/**
 * Trial timeline mapper (task 10.7) — turns a trial artifact bundle
 * (manifest.json + bus_events.jsonl + audit_log.jsonl) into one model with
 * every marker positioned in **bus time** (ms since session start).
 *
 * Channel semantics (see audiobus recorder + manifest):
 *  - user.wav (16 kHz) is NOMINALLY timeline-aligned (it includes
 *    SilenceKeeper silence), but only recorders that gap-fill per chunk and
 *    write `timeline_origin_ms` into the manifest are exact. Legacy bundles
 *    drift seconds behind bus time; lib/align.ts measures and corrects the
 *    mapping for playback and painting.
 *  - agent.wav (24 kHz) is AS-PLAYED: only audio that actually reached the
 *    caller, concatenated. Each agent utterance is one contiguous slice of
 *    agent.wav, closed EITHER by agent_speech_end (fully played) OR by a bus
 *    `interrupted` event (barge-in: only played_ms was heard, and only that
 *    much was written to the WAV, followed by a manifest flush marker pinning
 *    the exact wav position). An interrupted utterance therefore has NO
 *    agent_speech_end — naively zipping starts with ends after a barge-in
 *    mispairs every later utterance and paints impossible overlaps (a serial
 *    playout queue cannot overlap itself). Playback schedules each slice at
 *    its bus_start on the shared clock.
 *  - `agent_speech_end.duration_ms` counts played audio only; the event's
 *    timestamp additionally rides out `starved_ms` of jitter-buffer underrun
 *    gaps, so extents derived from timestamps must subtract starved_ms.
 *  - `interrupted` events carry played/unplayed ms where the recorder had
 *    them; the agent lane shades the unplayed tail of the interrupted turn.
 */

export interface BusEvent {
  timestamp_ms: number
  type: string
  [key: string]: unknown
}

/** Recorder markers: the Python recorder writes `[position_ms, label]`
 *  tuples; older hand-written bundles used `{ wav_ms, label }` objects. */
export type ChannelMarker = [number, string] | { wav_ms?: number; bus_ms?: number; label?: string }

export interface ChannelManifest {
  filename: string
  sample_rate: number
  duration_ms: number
  markers: ChannelMarker[]
  /** Bus time of the first recorded user chunk (gap-filling recorders only).
   *  When present, user-wav time == bus time - origin, exactly. */
  timeline_origin_ms?: number | null
}

export interface TrialManifest {
  channels: { user: ChannelManifest; agent: ChannelManifest }
  events: { filename: string; count: number }
  bus_time_ms_at_close: number
  /** Manifest schema version. >=2 = synchronized conversation master present.
   *  Absent on pre-v2 (legacy) bundles: replay timing may be approximate. */
  format_version?: number
}

export interface UserSegment {
  turnIndex: number
  busStartMs: number
  busEndMs: number
  cancelled: boolean
}

export interface Interruption {
  busMs: number
  /** Three distinct interruption kinds, classified from the `cause` field
   *  (Task 1) when present, else from heuristic observation:
   *
   *  - caller_bargein: the scripted caller spoke over the agent and PLAYOUT
   *    WAS CUT (carries played/unplayed ms; the unplayed tail is the hatched
   *    shading). Sourced from a bus `interrupted` event whose `cause` is
   *    `server_yield` AND a `simulator_barge_in_trigger` audit event exists
   *    within the preceding 2000 ms, OR from a legacy bundle (no `cause`)
   *    where the old heuristic applies.
   *  - model_yield: the Live API server heard the caller (or noise) while the
   *    model was answering; the in-flight answer was cancelled before it ever
   *    played. Nothing was cut from the played audio. Sourced from an
   *    audit-log `interrupted` notice, or from a bus `interrupted` with
   *    `cause === 'server_yield'` and no committed barge-in trigger nearby.
   *  - bench_cut: the eval bench itself cut the agent (deadline or
   *    barge-in backstop), not a genuine caller barge-in. Sourced from a bus
   *    `interrupted` with `cause === 'bench_deadline'` or
   *    `cause === 'bench_bargein_backstop'`. */
  kind: 'caller_bargein' | 'model_yield' | 'bench_cut'
  /** How this classification was derived:
   *  - 'cause': the bus event carried a Task-1 `cause` field — ground truth.
   *  - 'heuristic': no `cause` field (legacy bundle) — reconstructed from
   *    event timing and position, same as the pre-Task-1 logic. */
  provenance: 'cause' | 'heuristic'
  playedMs: number | null
  unplayedMs: number | null
  segmentIndex: number | null // index into agent segments, when attributable
}

export interface AgentSegment {
  index: number
  turnHint: number | null
  busStartMs: number
  busEndMs: number
  wavStartMs: number // offset into agent.wav (as-played)
  durationMs: number
  starvedMs: number
  /** Per-underrun starvation spans within this utterance.
   *  Each entry records when a single underrun was emitted (startMs = underrun
   *  event timestamp_ms in absolute bus time) and its duration (durMs).
   *  The v2+ recorder gap-fills starvation with silence in agent.wav so the
   *  gap IS audible during replay.  Empty array when no underruns occurred. */
  starvedSpans: Array<{ startMs: number; durMs: number }>
  interruption: Interruption | null
}

export interface ToolMarker {
  busMs: number
  kind: 'tool_call' | 'tool_response' | 'tool_cancellation'
  name: string
  callId: string | null
  turn: number | null
  payload: Record<string, unknown>
}

export interface SimBrainSpan {
  busStartMs: number
  busEndMs: number | null
  timedOut: boolean
}

export interface TranscriptEntry {
  busMs: number
  speaker: 'user' | 'agent'
  /** Canonical text source: heard = Gemini's input transcription of the user
   *  (preferred); sim-text = the simulator script (fallback when no
   *  transcription arrived); spoken = the agent's output transcription. */
  kind: 'sim-text' | 'heard' | 'spoken'
  /** Unified conversation turn: turn N = user utterance N + the agent
   *  response that follows it. Same scheme for user and agent rows. */
  turn: number | null
  text: string
  /** User rows only: the simulator script, when it materially differs from
   *  the heard transcription (normalized comparison). Rendered as an
   *  expandable secondary line, never as a separate row. */
  scriptText: string | null
}

export interface TimelineModel {
  durationMs: number
  userSegments: UserSegment[]
  agentSegments: AgentSegment[]
  interruptions: Interruption[]
  toolMarkers: ToolMarker[]
  simBrain: SimBrainSpan[]
  transcript: TranscriptEntry[]
  /** Manifest schema version: >=2 = synchronized master + gap-filled user.wav.
   *  null when the manifest is absent or pre-v2 (legacy bundle). */
  formatVersion: number | null
  /** Bus time of the first recorded user chunk (gap-filling recorders only).
   *  null means no origin info is available — Task 5 must run anchor detection
   *  instead of assuming t=0. Sourced from the user channel only; v2 writes
   *  identical origins to both channels and agent origin is irrelevant to
   *  user-WAV placement. */
  timelineOriginMs: number | null
  /** How the user-wav audio is placed on the timeline (populated by Task 5).
   *  undefined until a re-anchor pass runs. */
  userAlignment?: 'origin' | 'concat' | 'anchored' | 'unaligned'
  /** Task 5: uplink receipt honesty — windows where the mic sent audio into a
   *  dead socket (session reconnect) and the delivery is unconfirmed.
   *  startMs = bus time of the FIRST swallowed chunk (span start).
   *  durMs = total duration of the unconfirmed window.
   *  Sourced from `uplink_delivery_unconfirmed` bus events. */
  unconfirmedSpans: Array<{ startMs: number; durMs: number }>
}

export function parseJsonl(text: string): BusEvent[] {
  const out: BusEvent[] = []
  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      out.push(JSON.parse(trimmed) as BusEvent)
    } catch {
      /* tolerate a torn final line from a live tail */
    }
  }
  return out
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

function userSegments(bus: BusEvent[]): UserSegment[] {
  const open = new Map<number, { busStartMs: number; durationMs: number | null }>()
  const segments: UserSegment[] = []
  for (const e of bus) {
    if (e.type === 'user_speech_start') {
      const turn = num(e.turn_index) ?? -1
      open.set(turn, { busStartMs: e.timestamp_ms, durationMs: num(e.duration_ms) })
    } else if (e.type === 'user_speech_end') {
      const turn = num(e.turn_index) ?? -1
      const started = open.get(turn)
      if (!started) continue
      open.delete(turn)
      const sent = num(e.sent_ms) ?? started.durationMs ?? e.timestamp_ms - started.busStartMs
      segments.push({
        turnIndex: turn,
        busStartMs: started.busStartMs,
        busEndMs: started.busStartMs + sent,
        cancelled: e.cancelled === true,
      })
    }
  }
  // Still-open segment (live tail): close at its planned duration.
  for (const [turn, started] of open) {
    segments.push({
      turnIndex: turn,
      busStartMs: started.busStartMs,
      busEndMs: started.busStartMs + (started.durationMs ?? 0),
      cancelled: false,
    })
  }
  return segments.sort((a, b) => a.busStartMs - b.busStartMs)
}

/** Agent-channel flush-marker wav positions, in flush (interruption) order.
 *  The recorder pins one immediately after writing an interrupted utterance's
 *  played prefix, so each is the exact wav offset where the NEXT utterance's
 *  audio begins. Accepts both recorder tuples and legacy object markers. */
function agentFlushMarkersMs(manifest: TrialManifest | null): number[] {
  const out: number[] = []
  for (const m of manifest?.channels.agent.markers ?? []) {
    if (Array.isArray(m)) {
      const pos = num(m[0])
      if (pos !== null && m[1] === 'flush') out.push(pos)
    } else if (m && typeof m === 'object') {
      const pos = num(m.wav_ms)
      if (pos !== null && (m.label === undefined || m.label === 'flush')) out.push(pos)
    }
  }
  return out
}

function agentSegments(bus: BusEvent[], manifest: TrialManifest | null): AgentSegment[] {
  const segments: AgentSegment[] = []
  let pending: { busStartMs: number; turnHint: number | null } | null = null
  let wavCursor = 0
  const flushMarks = agentFlushMarkersMs(manifest)
  let flushesSeen = 0
  /** Underrun spans accumulated for the currently-open utterance. */
  let pendingStarvedSpans: Array<{ startMs: number; durMs: number }> = []

  const close = (
    durationMs: number,
    starvedMs: number,
    starvedSpans: Array<{ startMs: number; durMs: number }>,
  ) => {
    if (!pending) return
    segments.push({
      index: segments.length,
      turnHint: pending.turnHint,
      busStartMs: pending.busStartMs,
      // Painted extent = played audio + starvation gaps (the v2+ recorder
      // gap-fills starvation with silence in agent.wav, so the audible span
      // is played_ms + Σstarved_ms — matching the WAV content exactly).
      busEndMs: pending.busStartMs + durationMs + starvedMs,
      wavStartMs: wavCursor,
      durationMs,
      starvedMs,
      starvedSpans,
      interruption: null,
    })
    // Advance by played + starved: agent.wav contains both the PCM quanta and
    // the silence zeros gap-filled by the recorder across each underrun gap.
    wavCursor += durationMs + starvedMs
    pending = null
  }

  for (const e of bus) {
    if (e.type === 'agent_speech_start') {
      // A start while an utterance is still open means its end/interrupted
      // event was lost. Close the dangling utterance with zero as-played
      // audio: the recorder writes the WAV only at end/flush, so consuming
      // wav time here would shift every later segment's audio.
      close(0, 0, [])
      pending = { busStartMs: e.timestamp_ms, turnHint: num(e.turn_hint) }
      pendingStarvedSpans = []
    } else if (e.type === 'underrun' && pending) {
      // Mid-utterance jitter-buffer underrun: record the span so the painter
      // can shade it distinctly.
      // playout.py emits `underrun` at REFILL time (when buffering resumes);
      // the silence occupied [ts - starved_ms, ts], so startMs = ts - starved_ms
      // is the stall onset — the physically correct start of the silent gap.
      const starvedMs = num(e.starved_ms) ?? 0
      if (starvedMs > 0) {
        pendingStarvedSpans.push({ startMs: e.timestamp_ms - starvedMs, durMs: starvedMs })
      }
    } else if (e.type === 'agent_speech_end' && pending) {
      const starvedMs = num(e.starved_ms) ?? 0
      // duration_ms counts played audio only; the event timestamp is
      // additionally extended by starvation gaps, so the timestamp-derived
      // fallback subtracts starved_ms to stay an as-played extent.
      const durationMs =
        num(e.duration_ms) ?? Math.max(0, e.timestamp_ms - pending.busStartMs - starvedMs)
      close(durationMs, starvedMs, pendingStarvedSpans)
      pendingStarvedSpans = []
    } else if (e.type === 'interrupted') {
      // Barge-in: playout was cut after played_ms; there will be no
      // agent_speech_end for this utterance. Only played_ms of audio reached
      // the caller. Underruns that REFILLED before the cut were gap-filled
      // into agent.wav (each recorded underrun event implies a refill), so
      // the WAV holds played + Σstarved content — account for both, exactly
      // as the agent_speech_end path does. The interrupted event itself
      // carries no starved_ms; the accumulated underrun spans are the truth.
      if (pending) {
        const starvedMs = pendingStarvedSpans.reduce((s, sp) => s + sp.durMs, 0)
        // played_ms from the event is already starvation-free (playout-time
        // accounting); the timestamp-derived fallback must subtract the gaps.
        const playedMs =
          num(e.played_ms) ?? Math.max(0, e.timestamp_ms - pending.busStartMs - starvedMs)
        close(playedMs, starvedMs, pendingStarvedSpans)
      }
      pendingStarvedSpans = []
      // The recorder pins ONE flush marker per interrupted event (the tap
      // subscribes to the tee), INCLUDING flushes of audio that was buffered
      // but never started playing (no agent_speech_start → no pending here).
      // Consume the mark unconditionally so later flush marks stay paired
      // with their own interrupted events; it is authoritative over
      // cumulative bookkeeping when present.
      const mark = flushMarks[flushesSeen++]
      if (mark !== undefined) wavCursor = mark
    }
  }
  // A serial playout queue cannot overlap itself: whatever the events said,
  // clamp each segment (extent AND wav slice, so paint == playback) to the
  // next segment's start. No-op for well-formed data.
  for (let i = 0; i + 1 < segments.length; i++) {
    const cur = segments[i]!
    const next = segments[i + 1]!
    if (cur.busEndMs > next.busStartMs) {
      cur.busEndMs = Math.max(cur.busStartMs, next.busStartMs)
      cur.durationMs = cur.busEndMs - cur.busStartMs
    }
  }
  return segments
}

/** How long after a segment's as-played end an `interrupted` event may stamp
 *  and still be attributed to that segment (flush stamps trail the cut). */
const INTERRUPT_ATTACH_TOLERANCE_MS = 250

/** An audit-log server notice within this window of a bus playout cut is the
 *  same barge-in seen from the server's side — keep ONE caller_bargein
 *  marker, not a second model_yield on top of it.
 *
 *  NOTE: dedupe is applied ONLY when the bus cut has provenance:'heuristic'
 *  (legacy bundles). When provenance:'cause' is present the bus event and the
 *  audit notice are independent facts and both are emitted — the server yield
 *  is a genuine independent observation even when a bench cut fired. */
const INTERRUPT_DEDUPE_WINDOW_MS = 1000

/** How far before a bus `interrupted` event (in bus time) we look for a
 *  `simulator_barge_in_trigger` event to confirm the cause. The worker emits
 *  the trigger through the tee sink onto the BUS stream (bus_events.jsonl);
 *  we also accept it from the audit stream for hand-written legacy bundles. */
const BARGE_IN_TRIGGER_LOOKBACK_MS = 2000

function attachInterruptions(
  segments: AgentSegment[],
  bus: BusEvent[],
  audit: BusEvent[],
): Interruption[] {
  const out: Interruption[] = []
  // Track bus timestamps of server_yield-derived markers (cause-provenance).
  // session.py emits both a bus `interrupted` and an audit `interrupted` notice
  // on the SAME flush for server_yield events, so the audit notice is NOT an
  // independent fact — it is the same physical event seen from the server side.
  // We dedupe audit notices near these markers exactly as we do for heuristic
  // barge-ins.  bench_cut and other cause-provenance markers DO emit genuinely
  // independent audit notices, so those are NOT deduped here.
  const serverYieldBusMs = new Set<number>()
  // Committed barge-in evidence. The worker emits simulator_barge_in_trigger
  // on the BUS stream (tee → recorder.events → bus_events.jsonl); accept the
  // audit stream too so hand-written fixtures keep working.
  const bargeInTriggerMs = [...bus, ...audit]
    .filter((e) => e.type === 'simulator_barge_in_trigger')
    .map((e) => e.timestamp_ms)

  // (a) bus `interrupted` = playout cuts. Classification depends on the
  //     Task-1 `cause` field when present (provenance:'cause'); legacy bundles
  //     with no `cause` fall through to the old heuristic (provenance:'heuristic').
  for (const e of bus) {
    if (e.type !== 'interrupted') continue
    const busMs = e.timestamp_ms
    // The interrupted turn: the segment containing the event, else the
    // nearest segment ending just before it (an interrupted utterance closes
    // at busStart + played_ms, a few ms before the event's own stamp).
    let segmentIndex: number | null = null
    for (const s of segments) {
      if (busMs >= s.busStartMs && busMs <= s.busEndMs) {
        segmentIndex = s.index
        break
      }
    }
    if (segmentIndex === null) {
      for (const s of segments) {
        if (s.busStartMs <= busMs && busMs - s.busEndMs <= INTERRUPT_ATTACH_TOLERANCE_MS) {
          segmentIndex = s.index // keep scanning: the latest such segment wins
        }
      }
    }
    const playedMs = num(e.played_ms)
    const unplayedMs = num(e.unplayed_ms)

    // Determine kind + provenance from the cause field (Task 1).
    const cause = typeof e.cause === 'string' ? e.cause : undefined
    let kind: Interruption['kind']
    let provenance: Interruption['provenance']

    if (cause !== undefined && cause !== 'unspecified') {
      provenance = 'cause'
      if (cause === 'bench_deadline' || cause === 'bench_bargein_backstop') {
        kind = 'bench_cut'
      } else if (cause === 'server_yield') {
        // server_yield = model self-interrupted. Classify as caller_bargein iff
        // a committed simulator barge-in trigger exists within the lookback
        // window (the trigger is what actually caused the model to yield).
        const hasCommittedBargeIn = bargeInTriggerMs.some(
          (t) => t <= busMs && busMs - t <= BARGE_IN_TRIGGER_LOOKBACK_MS,
        )
        kind = hasCommittedBargeIn ? 'caller_bargein' : 'model_yield'
        // Record this timestamp so the audit pass can skip the co-emitted notice.
        serverYieldBusMs.add(busMs)
      } else {
        // Unknown future cause: keep existing heuristic default.
        kind = 'caller_bargein'
      }
    } else {
      // No cause (legacy bundle) or cause='unspecified': heuristic path —
      // bus `interrupted` was historically always a scripted barge-in.
      provenance = 'heuristic'
      kind = 'caller_bargein'
    }

    const marker: Interruption = { busMs, kind, provenance, playedMs, unplayedMs, segmentIndex }
    if (segmentIndex !== null) {
      const seg = segments[segmentIndex]
      if (seg) {
        // Without explicit played/unplayed, derive from playout position
        // (clamped to the as-played extent).
        if (marker.playedMs === null)
          marker.playedMs = Math.min(seg.durationMs, busMs - seg.busStartMs)
        if (marker.unplayedMs === null)
          marker.unplayedMs = Math.max(0, seg.durationMs - marker.playedMs)
        seg.interruption = marker
      }
    }
    out.push(marker)
  }
  // (b) audit `interrupted` = Live API server notices: the model yielded to
  // the caller and its in-flight answer was cancelled — nothing was cut from
  // the played audio, so these never attach to a segment (no hatching).
  //
  // Dedupe rules (skip the audit notice when it is NOT an independent fact):
  //  1. Heuristic barge-ins: an audit notice within INTERRUPT_DEDUPE_WINDOW_MS
  //     of a heuristic caller_bargein IS that barge-in seen from the server's
  //     side — they are the same physical event (legacy bundles only).
  //  2. server_yield-derived markers: session.py co-emits both a bus interrupted
  //     event (cause='server_yield') and an audit interrupted notice on the same
  //     flush — they are the same physical event, so the audit notice is a
  //     duplicate.  Dedupe applies to both caller_bargein and model_yield markers
  //     whose cause was server_yield.
  //  bench_cut and other cause-provenance markers are genuinely independent
  //  from any audit notice — both are kept.
  for (const e of audit) {
    if (e.type !== 'interrupted') continue
    const busMs = e.timestamp_ms
    const isSameCut =
      // Rule 1: heuristic barge-in
      out.some(
        (m) =>
          m.provenance === 'heuristic' &&
          m.kind === 'caller_bargein' &&
          Math.abs(m.busMs - busMs) <= INTERRUPT_DEDUPE_WINDOW_MS,
      ) ||
      // Rule 2: server_yield-derived marker (cause-provenance)
      [...serverYieldBusMs].some(
        (serverMs) => Math.abs(serverMs - busMs) <= INTERRUPT_DEDUPE_WINDOW_MS,
      )
    if (isSameCut) continue
    out.push({
      busMs,
      kind: 'model_yield',
      provenance: 'heuristic',
      playedMs: num(e.played_ms),
      unplayedMs: num(e.unplayed_ms),
      segmentIndex: null,
    })
  }
  return out.sort((a, b) => a.busMs - b.busMs)
}

function toolMarkers(audit: BusEvent[]): ToolMarker[] {
  // session.py emits Live API cancellations as 'tool_call_cancellation'
  // (with the cancelled ids in .payload); accept the short historical name
  // too. Both normalize to the 'tool_cancellation' marker kind.
  const kinds = new Set(['tool_call', 'tool_response', 'tool_cancellation', 'tool_call_cancellation'])
  return audit
    .filter((e) => kinds.has(e.type))
    .map((e) => ({
      busMs: e.timestamp_ms,
      kind: (e.type === 'tool_call_cancellation' ? 'tool_cancellation' : e.type) as ToolMarker['kind'],
      name: typeof e.tool_name === 'string' ? e.tool_name : '(unknown tool)',
      callId: typeof e.tool_call_id === 'string' ? e.tool_call_id : null,
      turn: num(e.turn),
      payload: (e.arguments ?? e.response ?? e.payload ?? {}) as Record<string, unknown>,
    }))
}

/** Task 5: collect uplink_delivery_unconfirmed events into unconfirmed spans.
 *  timestamp_ms on the event is the span START (first swallowed chunk's grid
 *  time — the emitter anchors at start, not end). */
function uplink_unconfirmed_spans(bus: BusEvent[]): Array<{ startMs: number; durMs: number }> {
  return bus
    .filter((e) => e.type === 'uplink_delivery_unconfirmed')
    .map((e) => ({ startMs: e.timestamp_ms, durMs: num(e.duration_ms) ?? 0 }))
}

function simBrainSpans(bus: BusEvent[]): SimBrainSpan[] {
  const spans: SimBrainSpan[] = []
  let open: SimBrainSpan | null = null
  for (const e of bus) {
    if (e.type === 'sim_brain_start') {
      open = { busStartMs: e.timestamp_ms, busEndMs: null, timedOut: false }
      spans.push(open)
    } else if ((e.type === 'sim_brain_end' || e.type === 'sim_brain_timeout') && open) {
      open.busEndMs = e.timestamp_ms
      open.timedOut = e.type === 'sim_brain_timeout'
      open = null
    }
  }
  return spans
}

/** Normalize an utterance for material-difference / similarity checks:
 *  lowercase, strip everything but letters+digits+spaces ("Q-F-7" == "QF7",
 *  "15:40" == "1540"), collapse whitespace. */
export function normalizeUtterance(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, '')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Dice coefficient over normalized token sets, in [0, 1]. */
function utteranceSimilarity(a: string, b: string): number {
  const ta = new Set(normalizeUtterance(a).split(' ').filter(Boolean))
  const tb = new Set(normalizeUtterance(b).split(' ').filter(Boolean))
  if (!ta.size || !tb.size) return 0
  let common = 0
  for (const t of ta) if (tb.has(t)) common++
  return (2 * common) / (ta.size + tb.size)
}

/**
 * Assign each input_transcription event to a user turn.
 *
 * Gemini's input transcriptions can lag by a whole turn (live-pert-combined:
 * turn 2's text arrives only after turn 3 ends), and one utterance can split
 * into several transcription events (live-trial-5 turn 3 → four events). So
 * timestamps alone are wrong. Rules, in order:
 *  - causality: an event can only belong to a turn that started before it;
 *  - monotonicity: assignments never move backwards across events;
 *  - within the candidates, best normalized-token similarity to that turn's
 *    script wins; with no usable script signal, the latest started turn wins.
 */
function assignHeardToTurns(
  events: { timestampMs: number; text: string }[],
  turns: { busStartMs: number; script: string | null }[],
): number[] {
  const out: number[] = []
  let floor = 0
  for (const e of events) {
    let last = floor
    while (last + 1 < turns.length && (turns[last + 1]?.busStartMs ?? Infinity) <= e.timestampMs) {
      last++
    }
    let best = last // default: latest turn that started before the event
    let bestSim = 0.15 // similarity must beat this to override the default
    for (let j = floor; j <= last; j++) {
      const script = turns[j]?.script
      if (!script) continue
      const sim = utteranceSimilarity(e.text, script)
      if (sim > bestSim) {
        bestSim = sim
        best = j
      }
    }
    out.push(best)
    floor = best
  }
  return out
}

function transcript(
  bus: BusEvent[],
  audit: BusEvent[],
  segments: UserSegment[],
  agents: AgentSegment[],
): TranscriptEntry[] {
  const turns = [...segments].sort((a, b) => a.busStartMs - b.busStartMs)
  // Unified turn numbers: the recorded 1-based turn_index when present,
  // else the ordinal position. Agent rows reuse the number of the user turn
  // they respond to.
  const turnNumber = (i: number) => {
    const idx = turns[i]?.turnIndex ?? -1
    return idx >= 0 ? idx : i + 1
  }
  const scripts = new Map<number, string>()
  for (const e of bus) {
    if (e.type === 'user_speech' && typeof e.text === 'string') {
      const turn = num(e.turn)
      const i = turns.findIndex((s) => s.turnIndex === turn)
      if (i >= 0) scripts.set(i, e.text)
    }
  }

  // Merge input transcriptions into their user turns (see assignHeardToTurns).
  const heardEvents = audit
    .filter((e) => e.type === 'input_transcription' && typeof e.text === 'string' && e.text)
    .map((e) => ({ timestampMs: e.timestamp_ms, text: e.text as string }))
  const heardByTurn = new Map<number, string[]>()
  if (turns.length) {
    const assignment = assignHeardToTurns(
      heardEvents,
      turns.map((s, i) => ({ busStartMs: s.busStartMs, script: scripts.get(i) ?? null })),
    )
    heardEvents.forEach((e, k) => {
      const i = assignment[k] ?? 0
      const list = heardByTurn.get(i)
      if (list) list.push(e.text)
      else heardByTurn.set(i, [e.text])
    })
  }

  const entries: TranscriptEntry[] = []
  turns.forEach((seg, i) => {
    const script = scripts.get(i) ?? null
    const heard = heardByTurn.get(i)?.join(' ').trim() || null
    const text = heard ?? script
    if (!text) return
    const materiallyDiffers =
      heard !== null && script !== null && normalizeUtterance(heard) !== normalizeUtterance(script)
    entries.push({
      busMs: seg.busStartMs, // anchored at speech start, not transcription arrival
      speaker: 'user',
      kind: heard !== null ? 'heard' : 'sim-text',
      turn: turnNumber(i),
      text,
      scriptText: materiallyDiffers ? script : null,
    })
  })

  // Agent rows: group streamed output_transcription chunks per audit turn,
  // then anchor each group at the playout segment it belongs to (chunks
  // stream while the audio is being generated, so the nearest segment start
  // is the right anchor) and number it after the user turn it answers.
  const agentChunks = new Map<number, { firstMs: number; parts: string[] }>()
  for (const e of audit) {
    if (e.type !== 'output_transcription') continue
    const turn = num(e.turn) ?? -1
    const text = typeof e.text === 'string' ? e.text : ''
    const group = agentChunks.get(turn)
    if (group) group.parts.push(text)
    else agentChunks.set(turn, { firstMs: e.timestamp_ms, parts: [text] })
  }
  for (const group of agentChunks.values()) {
    const text = group.parts.join('').trim()
    if (!text) continue
    let seg: AgentSegment | null = null
    for (const s of agents) {
      if (!seg || Math.abs(s.busStartMs - group.firstMs) < Math.abs(seg.busStartMs - group.firstMs))
        seg = s
    }
    const busMs = seg ? seg.busStartMs : group.firstMs
    // The user turn this response follows (same numbering scheme).
    let userIdx = -1
    for (let i = 0; i < turns.length; i++) {
      if ((turns[i]?.busStartMs ?? Infinity) <= busMs) userIdx = i
    }
    entries.push({
      busMs,
      speaker: 'agent',
      kind: 'spoken',
      turn: userIdx >= 0 ? turnNumber(userIdx) : null,
      text,
      scriptText: null,
    })
  }
  return entries.sort(
    (a, b) => a.busMs - b.busMs || (a.speaker === b.speaker ? 0 : a.speaker === 'user' ? -1 : 1),
  )
}

export function buildTimeline(
  manifest: TrialManifest | null,
  busEvents: BusEvent[],
  auditEvents: BusEvent[],
): TimelineModel {
  const bus = [...busEvents].sort((a, b) => a.timestamp_ms - b.timestamp_ms)
  const audit = [...auditEvents].sort((a, b) => a.timestamp_ms - b.timestamp_ms)
  const users = userSegments(bus)
  const agents = agentSegments(bus, manifest)
  const interruptions = attachInterruptions(agents, bus, audit)
  const lastEvent = Math.max(
    0,
    ...bus.map((e) => e.timestamp_ms),
    ...audit.map((e) => e.timestamp_ms),
    ...agents.map((s) => s.busEndMs),
    ...users.map((s) => s.busEndMs),
  )
  return {
    durationMs: manifest?.bus_time_ms_at_close ?? lastEvent,
    userSegments: users,
    agentSegments: agents,
    interruptions,
    toolMarkers: toolMarkers(audit),
    simBrain: simBrainSpans(bus),
    transcript: transcript(bus, audit, users, agents),
    formatVersion: manifest?.format_version ?? null,
    timelineOriginMs: manifest?.channels?.user?.timeline_origin_ms ?? null,
    unconfirmedSpans: uplink_unconfirmed_spans(bus),
  }
}

/** Agent-wav position (as-played ms) at a bus time, or null during agent silence. */
export function agentWavMsAtBus(segments: AgentSegment[], busMs: number): number | null {
  for (const s of segments) {
    if (busMs >= s.busStartMs && busMs < s.busEndMs) return s.wavStartMs + (busMs - s.busStartMs)
  }
  return null
}

/** Bus time for an agent-wav position (inverse of agentWavMsAtBus). */
export function busMsAtAgentWav(segments: AgentSegment[], wavMs: number): number | null {
  for (const s of segments) {
    if (wavMs >= s.wavStartMs && wavMs < s.wavStartMs + s.durationMs) {
      return s.busStartMs + (wavMs - s.wavStartMs)
    }
  }
  return null
}
