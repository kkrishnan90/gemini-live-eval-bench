import type { WavSlice } from '../lib/align'

/**
 * WebAudio transport for continuous, unmanipulated dual-channel audio.
 *
 * Plays userBuffer and agentBuffer directly as unbroken streams aligned 1:1
 * on the bus clock from session onset t=0. No heuristic slicing, chopping,
 * or silence skipping is applied.
 *
 * For legacy bundles (format_version !== 2), agent (and eventually user)
 * slices can be passed in; each slice becomes its own AudioBufferSourceNode
 * scheduled at the exact bus time it was played. This places each slice's
 * audible audio at the correct clock position without the whole-buffer offset
 * approximation. v2 / mixBuffer paths are entirely unchanged.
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
    } else {
      this.durationMs = typeof durationMs === 'number' ? durationMs : 0
      this.onEnded = options?.onEnded
      this.mixBuffer = null
      this.agentSlices = []
      this.userSlices = []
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
    return Math.min(
      this.durationMs,
      this.startedAtBusMs + (this.ctx.currentTime - this.startedAtCtxTime) * 1000,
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
    const offsetS = Math.max(0, fromBusMs / 1000)

    // Prefer the server-side conversation master: ONE continuous source,
    // zero client-side track summing. Falls back to dual user + agent when
    // no mix buffer is available (pre-v2 bundles or decode failure).
    if (this.mixBuffer) {
      if (offsetS < this.mixBuffer.duration) {
        const src = ctx.createBufferSource()
        src.buffer = this.mixBuffer
        src.connect(ctx.destination)
        src.start(t0, offsetS)
        this.sources.push(src)
      }
    } else {
      // Legacy / dual-buffer path: schedule each lane independently.
      // If per-slice arrays are provided, schedule one AudioBufferSourceNode
      // per slice (exact bus-clock placement). Otherwise fall back to the
      // whole-buffer offset (v2-dual behavior, unchanged).
      const scheduleLane = (buffer: AudioBuffer | null, slices: WavSlice[]) => {
        if (!buffer) return
        if (slices.length > 0) {
          // Per-slice scheduling: math places each slice so that at bus time B
          // the audible sample is exactly wav position wavStart + (B − busStart).
          // starved_ms splitting is out of scope (all repo bundles have 0 ms
          // starvation; if a bundle ever has non-zero starved_ms the played WAV
          // audio will still be correct — starvation only affects the painted
          // timeline extent, not the WAV content).
          for (const slice of slices) {
            const busEnd = slice.busStartMs + slice.durationMs
            if (busEnd <= fromBusMs) continue // fully in the past — skip
            const intoSlice = Math.max(0, fromBusMs - slice.busStartMs)
            const remaining = slice.durationMs - intoSlice
            if (remaining <= 0) continue
            const wavOffsetS = (slice.wavStartMs + intoSlice) / 1000
            if (wavOffsetS >= buffer.duration) continue
            // Future slices: scheduled ahead; current slice: scheduled now (t0).
            const whenInCtx = t0 + Math.max(0, slice.busStartMs - fromBusMs) / 1000
            const src = ctx.createBufferSource()
            src.buffer = buffer
            src.connect(ctx.destination)
            src.start(whenInCtx, wavOffsetS, remaining / 1000)
            this.sources.push(src)
          }
        } else {
          // Whole-buffer: unchanged v2-dual behavior.
          if (offsetS < buffer.duration) {
            const src = ctx.createBufferSource()
            src.buffer = buffer
            src.connect(ctx.destination)
            src.start(t0, offsetS)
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

