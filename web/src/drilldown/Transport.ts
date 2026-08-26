import type { WavSlice } from '../lib/align'

/**
 * WebAudio transport for continuous, unmanipulated dual-channel audio.
 *
 * Plays userBuffer and agentBuffer directly as unbroken streams aligned 1:1
 * on the bus clock from session onset t=0. No heuristic slicing, chopping,
 * or silence skipping is applied.
 *
 * For legacy bundles (format_version < 2 or absent), agent (and eventually user)
 * slices can be passed in; each slice becomes its own AudioBufferSourceNode
 * scheduled at the exact bus time it was played. This places each slice's
 * audible audio at the correct clock position without the whole-buffer offset
 * approximation. v2+ / mixBuffer paths are entirely unchanged.
 *
 * End-of-playback is detected by a silent sentinel node stopped exactly at
 * `durationMs` on the audio clock.
 */

interface TransportOptions {
  skipSilences?: boolean
  onEnded?: () => void
  mixBuffer?: AudioBuffer | null
  /** Per-slice scheduling for the agent lane (legacy bundles only).
   *  Pass `clampSlicesToNextStart(agentSlices(model))` from align.ts.
   *  When empty / absent the lane falls back to whole-buffer scheduling. */
  agentSlices?: WavSlice[]
  /** Per-slice scheduling for the user lane (populated by Task 5).
   *  When empty / absent the lane falls back to whole-buffer scheduling. */
  userSlices?: WavSlice[]
  /** Bus time (ms) at which the synchronized WAV t=0 sample was recorded.
   *  For v2+ bundles: model.timelineOriginMs ?? 0.  Legacy: always 0.
   *  Affects the mix-buffer and whole-buffer paths only; per-slice lanes
   *  encode placement via WavSlice.busStartMs / wavStartMs and are
   *  origin-free by construction (wavStartMs is built from cumulative
   *  event durations, not from raw WAV time). */
  originMs?: number
}

export class Transport {
  private ctx: AudioContext | null = null
  private sources: AudioBufferSourceNode[] = []
  private sentinel: ConstantSourceNode | null = null
  private startedAtCtxTime = 0
  private startedAtBusMs = 0
  private _playing = false

  private readonly userBuffer: AudioBuffer | null
  private readonly agentBuffer: AudioBuffer | null
  private readonly mixBuffer: AudioBuffer | null
  private readonly durationMs: number
  private readonly onEnded?: () => void
  private readonly agentSlices: WavSlice[]
  private readonly userSlices: WavSlice[]
  private readonly originMs: number

  constructor(
    userBuffer: AudioBuffer | null,
    agentBuffer: AudioBuffer | null,
    durationMsOrUserSlices: number | unknown[],
    optionsOrAgentSlices?: TransportOptions | unknown[],
    _silence?: unknown[],
    durationMs?: number,
    options?: { skipSilences?: boolean; onEnded?: () => void },
  ) {
    this.userBuffer = userBuffer
    this.agentBuffer = agentBuffer

    if (typeof durationMsOrUserSlices === 'number') {
      this.durationMs = durationMsOrUserSlices
      const opts = optionsOrAgentSlices as TransportOptions | undefined
      this.onEnded = opts?.onEnded
      this.mixBuffer = opts?.mixBuffer ?? null
      this.agentSlices = opts?.agentSlices ?? []
      this.userSlices = opts?.userSlices ?? []
      this.originMs = opts?.originMs ?? 0
    } else {
      this.durationMs = typeof durationMs === 'number' ? durationMs : 0
      this.onEnded = options?.onEnded
      this.mixBuffer = null
      this.agentSlices = []
      this.userSlices = []
      this.originMs = 0
    }
  }

  get playing(): boolean {
    return this._playing
  }

  get skipSilences(): boolean {
    return false
  }

  set skipSilences(_on: boolean) {
    // No-op: continuous single-flow playback with zero silence skipping
  }

  /** Current playhead position in bus ms. */
  positionMs(): number {
    if (!this._playing || !this.ctx) return this.startedAtBusMs
    // startedAtCtxTime is the SCHEDULED start (ctx.currentTime + 50 ms pre-roll
    // at play()). During that pre-roll the elapsed term is negative; clamp to
    // the seek position so pause()/seek() right after play() can never walk
    // the playhead backwards (play(0) → pause() used to yield −50 ms).
    return Math.min(
      this.durationMs,
      Math.max(
        this.startedAtBusMs,
        this.startedAtBusMs + (this.ctx.currentTime - this.startedAtCtxTime) * 1000,
      ),
    )
  }

  play(fromBusMs: number): void {
    this.stopSources()
    this.ctx ??= new AudioContext()
    const ctx = this.ctx
    if (ctx.state === 'suspended') void ctx.resume()
    const t0 = ctx.currentTime + 0.05
    this.startedAtCtxTime = t0
    this.startedAtBusMs = fromBusMs

    // v2 WAV: t=0 in the file corresponds to bus t=originMs.
    // Audible sample at bus B = wav(B − originMs).
    // fromBusMs < originMs means the bus time is before audio began →
    // delay the source start by (originMs − fromBusMs) ms with wav offset 0.
    // For legacy bundles originMs is always 0 (no correction applied).
    const wavOffsetS = Math.max(0, (fromBusMs - this.originMs) / 1000)
    const startDelayS = Math.max(0, (this.originMs - fromBusMs) / 1000)

    // Prefer the server-side conversation master: ONE continuous source,
    // zero client-side track summing. Falls back to dual user + agent when
    // no mix buffer is available (pre-v2 bundles or decode failure).
    if (this.mixBuffer) {
      if (wavOffsetS < this.mixBuffer.duration) {
        const src = ctx.createBufferSource()
        src.buffer = this.mixBuffer
        src.connect(ctx.destination)
        src.start(t0 + startDelayS, wavOffsetS)
        this.sources.push(src)
      }
    } else {
      // Legacy / dual-buffer path: schedule each lane independently.
      // If per-slice arrays are provided, schedule one AudioBufferSourceNode
      // per slice (exact bus-clock placement). Otherwise fall back to the
      // whole-buffer offset (v2-dual behavior, with origin correction).
      const scheduleLane = (buffer: AudioBuffer | null, slices: WavSlice[]) => {
        if (!buffer) return
        if (slices.length > 0) {
          // Per-slice scheduling: math places each slice so that at bus time B
          // the audible sample is exactly wav position wavStart + (B − busStart).
          //
          // Starvation note (Task 4): WavSlice.durationMs = played audio only
          // (= AgentSegment.durationMs, excludes starved_ms).  The v2+ recorder
          // gap-fills starvation with silence zeros in agent.wav, so the WAV
          // contains played_ms + starved_ms of content per utterance.  The
          // legacy per-slice path does NOT account for this: each slice is
          // scheduled for durationMs seconds and the trailing WAV silence plays
          // through naturally at the correct bus-clock position.  Audio is
          // therefore correct; the visual starvation shading is handled by
          // AgentSegment.starvedSpans in WaveformTimeline (Task 4), not here.
          //
          // No origin correction here: WavSlice.wavStartMs is built from
          // cumulative event durations (origin-free), not from raw WAV time.
          // The busStartMs↔wavStartMs mapping already encodes correct placement
          // on the bus clock without any knowledge of the WAV file's t=0 offset.
          for (const slice of slices) {
            const busEnd = slice.busStartMs + slice.durationMs
            if (busEnd <= fromBusMs) continue // fully in the past — skip
            const intoSlice = Math.max(0, fromBusMs - slice.busStartMs)
            const remaining = slice.durationMs - intoSlice
            if (remaining <= 0) continue
            const sliceWavOffsetS = (slice.wavStartMs + intoSlice) / 1000
            if (sliceWavOffsetS >= buffer.duration) continue
            // Future slices: scheduled ahead; current slice: scheduled now (t0).
            const whenInCtx = t0 + Math.max(0, slice.busStartMs - fromBusMs) / 1000
            const src = ctx.createBufferSource()
            src.buffer = buffer
            src.connect(ctx.destination)
            src.start(whenInCtx, sliceWavOffsetS, remaining / 1000)
            this.sources.push(src)
          }
        } else {
          // Whole-buffer: origin-corrected offset (same math as mix path above).
          if (wavOffsetS < buffer.duration) {
            const src = ctx.createBufferSource()
            src.buffer = buffer
            src.connect(ctx.destination)
            src.start(t0 + startDelayS, wavOffsetS)
            this.sources.push(src)
          }
        }
      }
      scheduleLane(this.userBuffer, this.userSlices)
      scheduleLane(this.agentBuffer, this.agentSlices)
    }

    // Silent sentinel: ends playback exactly when the bus timeline runs out.
    // onended also stops any in-flight buffer sources so audio never plays
    // beyond the timeline end.
    const remainingS = Math.max(0, (this.durationMs - fromBusMs) / 1000)
    const sentinel = ctx.createConstantSource()
    sentinel.offset.value = 0
    sentinel.connect(ctx.destination)
    sentinel.start(t0)
    sentinel.stop(t0 + remainingS)
    sentinel.onended = () => {
      if (this._playing) {
        // Set flags BEFORE stopSources() — stopSources nulls this.sentinel,
        // and onEnded may trigger re-entrant calls; flags must be stable first.
        this._playing = false
        this.startedAtBusMs = this.durationMs
        this.stopSources()          // buffers must not outlive the timeline
        this.onEnded?.()
      }
    }
    this.sentinel = sentinel

    this._playing = true
  }

  pause(): void {
    this.startedAtBusMs = this.positionMs()
    this.stopSources()
    this._playing = false
  }

  seek(busMs: number): void {
    const clamped = Math.max(0, Math.min(this.durationMs, busMs))
    if (this._playing) this.play(clamped)
    else this.startedAtBusMs = clamped
  }

  dispose(): void {
    this.stopSources()
    this._playing = false
    void this.ctx?.close()
    this.ctx = null
  }

  private stopSources(): void {
    for (const src of this.sources) {
      src.onended = null
      try {
        src.stop()
      } catch {
        /* not started yet */
      }
    }
    this.sources = []
    if (this.sentinel) {
      this.sentinel.onended = null
      try {
        this.sentinel.stop()
      } catch {
        /* not started yet */
      }
      this.sentinel = null
    }
  }
}
