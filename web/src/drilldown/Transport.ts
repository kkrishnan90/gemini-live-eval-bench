import { clampSlicesToNextStart, type SilenceRegion, type WavSlice } from '../lib/align'

/**
 * WebAudio transport for the dual-channel timeline.
 *
 * Both channels are scheduled the same way: as slope-1 slices of their WAV
 * pinned to bus time on one shared clock (AudioContext.currentTime). The
 * agent slices come straight from the as-played segments; the user slices
 * come from `computeUserSlices`, which corrects legacy recordings whose
 * user.wav drifted behind bus time (see lib/align.ts). Because the painted
 * playhead and the scheduler both consume the same slices, the audible
 * position always matches the waveform.
 *
 * End-of-playback is detected by a silent sentinel node stopped exactly at
 * `durationMs` on the audio clock — NOT by a buffer running out (a user WAV
 * shorter than the bus timeline used to end playback seconds early).
 *
 * Skip-silences: while playing, a periodic check tests whether the playhead
 * sits in a region where both lanes stay silent for > 1.5 s; if so it jumps
 * to 250 ms before the next speech onset. The UI playhead follows because it
 * polls positionMs().
 */
export class Transport {
  private ctx: AudioContext | null = null
  private sources: AudioBufferSourceNode[] = []
  private sentinel: ConstantSourceNode | null = null
  private skipTimer: ReturnType<typeof setInterval> | null = null
  private startedAtCtxTime = 0
  private startedAtBusMs = 0
  private _playing = false
  private _skipSilences: boolean

  private readonly userBuffer: AudioBuffer | null
  private readonly agentBuffer: AudioBuffer | null
  private readonly userSlices: WavSlice[]
  private readonly agentSlices: WavSlice[]
  private readonly silence: SilenceRegion[]
  private readonly durationMs: number
  private readonly onEnded?: () => void

  static readonly SKIP_MIN_REMAINING_MS = 1500
  static readonly SKIP_LEAD_IN_MS = 250

  constructor(
    userBuffer: AudioBuffer | null,
    agentBuffer: AudioBuffer | null,
    userSlices: WavSlice[],
    agentSlices: WavSlice[],
    silence: SilenceRegion[],
    durationMs: number,
    options?: { skipSilences?: boolean; onEnded?: () => void },
  ) {
    this.userBuffer = userBuffer
    this.agentBuffer = agentBuffer
    // Each lane is one serial channel: clamp slices so none extends past the
    // next slice's start — even malformed inputs can never double-mix audio.
    this.userSlices = clampSlicesToNextStart(userSlices)
    this.agentSlices = clampSlicesToNextStart(agentSlices)
    this.silence = silence
    this.durationMs = durationMs
    this._skipSilences = options?.skipSilences ?? true
    this.onEnded = options?.onEnded
  }

  get playing(): boolean {
    return this._playing
  }

  get skipSilences(): boolean {
    return this._skipSilences
  }

  set skipSilences(on: boolean) {
    this._skipSilences = on
  }

  /** Current playhead position in bus ms. */
  positionMs(): number {
    if (!this._playing || !this.ctx) return this.startedAtBusMs
    return Math.min(
      this.durationMs,
      this.startedAtBusMs + (this.ctx.currentTime - this.startedAtCtxTime) * 1000,
    )
  }

  /** Where the skip logic would land from `posMs`, or null if no jump is due. */
  skipTargetMs(posMs: number): number | null {
    for (const r of this.silence) {
      if (posMs >= r.startMs - 1 && posMs < r.endMs) {
        if (r.endMs - posMs > Transport.SKIP_MIN_REMAINING_MS) {
          return Math.min(this.durationMs, Math.max(posMs, r.endMs - Transport.SKIP_LEAD_IN_MS))
        }
        return null
      }
    }
    return null
  }

  play(fromBusMs: number): void {
    this.stopSources()
    this.ctx ??= new AudioContext()
    const ctx = this.ctx
    if (ctx.state === 'suspended') void ctx.resume()
    const t0 = ctx.currentTime + 0.05
    this.startedAtCtxTime = t0
    this.startedAtBusMs = fromBusMs

    this.scheduleSlices(ctx, this.userBuffer, this.userSlices, t0, fromBusMs)
    this.scheduleSlices(ctx, this.agentBuffer, this.agentSlices, t0, fromBusMs)

    // Silent sentinel: ends playback exactly when the bus timeline runs out,
    // on the same clock the sources use.
    const sentinel = ctx.createConstantSource()
    sentinel.offset.value = 0
    sentinel.connect(ctx.destination)
    sentinel.start(t0)
    sentinel.stop(t0 + Math.max(0, this.durationMs - fromBusMs) / 1000)
    sentinel.onended = () => {
      if (this._playing) {
        this._playing = false
        this.startedAtBusMs = this.durationMs
        this.clearSkipTimer()
        this.onEnded?.()
      }
    }
    this.sentinel = sentinel

    this._playing = true
    this.armSkipTimer()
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

  private scheduleSlices(
    ctx: AudioContext,
    buffer: AudioBuffer | null,
    slices: WavSlice[],
    t0: number,
    fromBusMs: number,
  ): void {
    if (!buffer) return
    for (const slice of slices) {
      const busEndMs = slice.busStartMs + slice.durationMs
      if (busEndMs <= fromBusMs) continue
      const intoSliceMs = Math.max(0, fromBusMs - slice.busStartMs)
      const when = t0 + Math.max(0, slice.busStartMs - fromBusMs) / 1000
      const offsetS = (slice.wavStartMs + intoSliceMs) / 1000
      const durS = (slice.durationMs - intoSliceMs) / 1000
      if (durS <= 0 || offsetS >= buffer.duration) continue
      const src = ctx.createBufferSource()
      src.buffer = buffer
      src.connect(ctx.destination)
      src.start(when, offsetS, durS)
      this.sources.push(src)
    }
  }

  private armSkipTimer(): void {
    this.clearSkipTimer()
    this.skipTimer = setInterval(() => {
      if (!this._playing || !this._skipSilences) return
      const target = this.skipTargetMs(this.positionMs())
      if (target !== null && target < this.durationMs) this.play(target)
    }, 120)
  }

  private clearSkipTimer(): void {
    if (this.skipTimer !== null) {
      clearInterval(this.skipTimer)
      this.skipTimer = null
    }
  }

  private stopSources(): void {
    this.clearSkipTimer()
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
