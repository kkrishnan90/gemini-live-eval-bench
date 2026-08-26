import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { WavSlice } from '../lib/align'
import { fmtMs } from '../lib/format'
import type { AgentSegment, TimelineModel } from '../lib/timeline'

/**
 * Compute the hatched "generated but never heard" region for an interrupted
 * agent segment. Returns the region in bus-time ms, or null when there is
 * nothing to shade (no interruption, or unplayedMs is 0/null).
 *
 * Exported so unit tests can exercise the geometry without touching the canvas.
 */
export function hatchExtent(
  seg: AgentSegment,
  durationMs: number,
): { startMs: number; endMs: number } | null {
  const intr = seg.interruption
  if (!intr || intr.playedMs === null) return null
  const unplayed = intr.unplayedMs ?? 0
  if (unplayed <= 0) return null
  const startMs = seg.busStartMs + intr.playedMs
  const endMs = Math.min(durationMs, startMs + unplayed)
  if (endMs <= startMs) return null
  return { startMs, endMs }
}

/**
 * Compute the starvation sub-regions for an agent segment.
 * Each span's startMs is the absolute bus time of the underrun event;
 * endMs = startMs + durMs.  Returns an empty array when the segment has
 * no starvation (the common case).
 *
 * Exported so unit tests can exercise the geometry without touching the canvas.
 */
export function starvedExtents(
  seg: AgentSegment,
): Array<{ startMs: number; endMs: number }> {
  return seg.starvedSpans.map((sp) => ({ startMs: sp.startMs, endMs: sp.startMs + sp.durMs }))
}

/**
 * Task 5: compute absolute extents for uplink_delivery_unconfirmed spans.
 * startMs is the span start (grid time of the first swallowed chunk);
 * endMs = startMs + durMs.
 *
 * Exported so unit tests can exercise the geometry without touching the canvas.
 */
export function unconfirmedExtents(
  spans: Array<{ startMs: number; durMs: number }>,
): Array<{ startMs: number; endMs: number }> {
  return spans.map((sp) => ({ startMs: sp.startMs, endMs: sp.startMs + sp.durMs }))
}

const LANE_H = 96
const RULER_H = 26
const TOTAL_H = LANE_H * 2 + RULER_H

/** Full text label for the agent lane. */
function agentLaneLabel(): string {
  return 'What the caller heard (agent leg, as played)'
}

interface Props {
  model: TimelineModel
  userBuffer: AudioBuffer | null
  agentBuffer: AudioBuffer | null
  /** Bus-time placement of user.wav content — same slices the Transport
   *  schedules, so the painted lane matches the audible position exactly. */
  userSlices: WavSlice[]
  /** Bus-time placement of agent.wav content for legacy bundles (format_version
   *  !== 2). Comes from TrialDrilldown as the SAME array passed to Transport so
   *  the painted lane is pixel-perfect with the audio. When absent/empty the
   *  agent lane falls back to whole-buffer painting (v2 path). */
  agentSlices?: WavSlice[]
  playheadMs: number
  onSeek: (busMs: number) => void
  dark: boolean
}

/** Max-abs peaks for a ms range of an AudioBuffer, one value per pixel bucket.
 *
 * The requested range keeps its OWN time scale even when it extends past the
 * end of the buffer: samples beyond the WAV read as silence (zero peaks).
 * Clamping the span to the buffer end (the old behavior) compressed the whole
 * WAV into the requested pixel width — a v2 agent.wav (origin-shifted, shorter
 * than the bus timeline) painted time-stretched and desynced from the audio.
 *
 * Exported so unit tests can pin the time-scale contract without a canvas. */
export function peaksForRange(
  buffer: AudioBuffer,
  startMs: number,
  endMs: number,
  buckets: number,
): Float32Array {
  const data = buffer.getChannelData(0)
  const s0 = Math.max(0, Math.floor((startMs / 1000) * buffer.sampleRate))
  const s1 = Math.ceil((endMs / 1000) * buffer.sampleRate)
  const out = new Float32Array(buckets)
  const span = Math.max(1, s1 - s0)
  for (let b = 0; b < buckets; b++) {
    const from = s0 + Math.floor((b / buckets) * span)
    // Reads past the buffer are silence; cap the scan at the data length so
    // long silent tails cost nothing.
    const to = Math.min(data.length, s0 + Math.floor(((b + 1) / buckets) * span))
    let peak = 0
    for (let i = from; i < to; i += 4) {
      const v = Math.abs(data[i] ?? 0)
      if (v > peak) peak = v
    }
    out[b] = peak
  }
  return out
}

function drawLane(
  g: CanvasRenderingContext2D,
  peaks: Float32Array,
  x: number,
  yMid: number,
  color: string,
) {
  g.fillStyle = color
  for (let i = 0; i < peaks.length; i++) {
    const h = Math.max(1, (peaks[i] ?? 0) * (LANE_H / 2 - 6))
    g.fillRect(x + i, yMid - h, 1, h * 2)
  }
}

export function WaveformTimeline({
  model,
  userBuffer,
  agentBuffer,
  userSlices,
  agentSlices,
  playheadMs,
  onSeek,
  dark,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(960)
  const [hoverMs, setHoverMs] = useState<number | null>(null)

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    setWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [])

  const pxPerMs = width / Math.max(1, model.durationMs)
  const xOf = useCallback((ms: number) => ms * pxPerMs, [pxPerMs])

  // Peaks are cached per (buffer, width); BOTH lanes are painted directly from
  // the continuous audio streams aligned to bus time.
  const userSlicePeaks = useMemo(() => {
    if (!userBuffer) return null
    return userSlices.map((slice) => {
      const px = Math.max(1, Math.round(slice.durationMs * pxPerMs))
      return peaksForRange(userBuffer, slice.wavStartMs, slice.wavStartMs + slice.durationMs, px)
    })
  }, [userBuffer, userSlices, pxPerMs])
  // Per-slice peaks for legacy bundles (agentSlices prop provided): mirrors the
  // user-slice mechanism so painting matches the Transport's scheduled positions.
  const agentSlicePeaks = useMemo(() => {
    if (!agentBuffer || !agentSlices || agentSlices.length === 0) return null
    return agentSlices.map((slice) => {
      const px = Math.max(1, Math.round(slice.durationMs * pxPerMs))
      return peaksForRange(agentBuffer, slice.wavStartMs, slice.wavStartMs + slice.durationMs, px)
    })
  }, [agentBuffer, agentSlices, pxPerMs])

  // Whole-buffer peaks for v2 bundles (no per-slice array). Skipped when the
  // per-slice path is active to avoid computing 20 k peaks that go unused.
  const agentPeaks = useMemo(() => {
    if (!agentBuffer || (agentSlices && agentSlices.length > 0)) return null
    const px = Math.max(1, Math.round(model.durationMs * pxPerMs))
    return peaksForRange(agentBuffer, 0, model.durationMs, px)
  }, [agentBuffer, agentSlices, model.durationMs, pxPerMs])

  const colors = useMemo(
    () => ({
      user: dark ? '#3987e5' : '#2a78d6',
      agent: dark ? '#199e70' : '#1baf7a',
      grid: dark ? '#2c2c2a' : '#e1e0d9',
      ink: dark ? '#c3c2b7' : '#52514e',
      unplayed: dark ? 'rgba(230,103,103,0.4)' : 'rgba(208,59,59,0.3)',
      /** Playout starvation — audible silence gap (network/generation stall).
       *  Distinct amber tint from the red unplayed-tail shading. */
      starved: dark ? 'rgba(230,165,50,0.45)' : 'rgba(200,130,20,0.35)',
      /** Uplink delivery unconfirmed — caller audio sent into a dead socket
       *  during session reconnect; delivery not verified.  Same amber family
       *  as starvation but on the user lane. */
      unconfirmed: dark ? 'rgba(230,165,50,0.45)' : 'rgba(200,130,20,0.35)',
      simBrain: dark ? 'rgba(144,133,233,0.5)' : 'rgba(74,58,167,0.35)',
      playhead: dark ? '#ffffff' : '#0b0b0b',
      surface: dark ? '#1a1a19' : '#fcfcfb',
    }),
    [dark],
  )

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || width <= 0) return
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = TOTAL_H * dpr
    const g = canvas.getContext('2d')
    if (!g) return
    g.scale(dpr, dpr)
    g.clearRect(0, 0, width, TOTAL_H)

    const userMid = LANE_H / 2
    const agentMid = LANE_H + RULER_H + LANE_H / 2

    // No background boxes behind the waveforms: the marks themselves show
    // speech extent; full-height tinted turn bands read as a dirty surface
    // against the lane (and double-tint where hover/selection land).

    // sim_brain spans: thin violet strip along the bottom of the user lane
    for (const span of model.simBrain) {
      const end = span.busEndMs ?? span.busStartMs + 200
      g.fillStyle = colors.simBrain
      g.fillRect(xOf(span.busStartMs), LANE_H - 4, Math.max(2, xOf(end) - xOf(span.busStartMs)), 3)
    }

    // Task 5: uplink delivery unconfirmed — thin amber strip at the top of
    // the user lane (3 px, same pattern as simBrain strip at the bottom).
    // These spans mark windows where the mic was sending audio into a dead
    // socket (session reconnect); delivery was not confirmed.
    for (const extent of unconfirmedExtents(model.unconfirmedSpans)) {
      const x0 = xOf(extent.startMs)
      const x1 = xOf(extent.endMs)
      g.fillStyle = colors.unconfirmed
      g.fillRect(x0, 0, Math.max(2, x1 - x0), 3)
    }

    // ruler
    g.fillStyle = colors.grid
    g.fillRect(0, LANE_H, width, 1)
    g.fillRect(0, LANE_H + RULER_H - 1, width, 1)
    const tickEveryMs =
      model.durationMs > 120_000 ? 15_000 : model.durationMs > 45_000 ? 10_000 : 5_000
    g.fillStyle = colors.ink
    g.font = '10px ui-monospace, monospace'
    for (let t = 0; t <= model.durationMs; t += tickEveryMs) {
      const x = xOf(t)
      g.fillRect(x, LANE_H, 1, 5)
      g.fillText(fmtMs(t), x + 3, LANE_H + 16)
    }

    // waveforms
    if (userSlicePeaks) {
      userSlices.forEach((slice, i) => {
        const peaks = userSlicePeaks[i]
        if (peaks) drawLane(g, peaks, xOf(slice.busStartMs), userMid, colors.user)
      })
    } else {
      // fallback when audio couldn't decode: solid turn blocks
      g.fillStyle = colors.user
      for (const seg of model.userSegments)
        g.fillRect(xOf(seg.busStartMs), userMid - 12, xOf(seg.busEndMs) - xOf(seg.busStartMs), 24)
    }
    // Legacy: per-slice peaks from the same array Transport uses — painted
    // position is pixel-perfect with the audible position.
    // v2: whole-buffer peak drawn starting at xOf(origin) so the waveform
    // aligns with the audio and event markers on the bus clock.
    if (agentSlicePeaks && agentSlices) {
      agentSlices.forEach((slice, i) => {
        const peaks = agentSlicePeaks[i]
        if (peaks) drawLane(g, peaks, xOf(slice.busStartMs), agentMid, colors.agent)
      })
    } else if (agentPeaks) {
      const agentOriginX = xOf(
        (model.formatVersion ?? 0) >= 2 ? (model.timelineOriginMs ?? 0) : 0,
      )
      drawLane(g, agentPeaks, agentOriginX, agentMid, colors.agent)
    } else {
      g.fillStyle = colors.agent
      for (const seg of model.agentSegments)
        g.fillRect(xOf(seg.busStartMs), agentMid - 12, xOf(seg.busEndMs) - xOf(seg.busStartMs), 24)
    }

    // played-vs-unplayed shading on interrupted agent turns (§16 gotcha #1)
    // hatchExtent() gives the REAL unplayed tail (busStart+playedMs →
    // busStart+playedMs+unplayedMs, capped at timeline end). busEndMs already
    // equals busStart+playedMs, so the old endX≈cutX 2-px sliver is gone.
    for (const seg of model.agentSegments) {
      const intr = seg.interruption
      if (!intr || intr.playedMs === null) continue
      const cutX = xOf(seg.busStartMs + intr.playedMs)
      const extent = hatchExtent(seg, model.durationMs)
      if (extent) {
        // Hatched region: the audio that was generated but never reached the
        // caller. No waveform here — that audio is NOT in agent.wav.
        const endX = xOf(extent.endMs)
        g.fillStyle = colors.unplayed
        g.fillRect(cutX, LANE_H + RULER_H, Math.max(2, endX - cutX), LANE_H)
        g.strokeStyle = colors.unplayed
        g.lineWidth = 1
        for (let x = cutX; x < endX; x += 6) {
          g.beginPath()
          g.moveTo(x, LANE_H + RULER_H + LANE_H)
          g.lineTo(Math.min(endX, x + 6), LANE_H + RULER_H)
          g.stroke()
        }
      } else {
        // unplayedMs is 0/null: keep the minimal 2-px cut indicator so the
        // cut point is still visible (the red triangle marker is separate).
        g.fillStyle = colors.unplayed
        g.fillRect(cutX, LANE_H + RULER_H, 2, LANE_H)
      }
    }

    // Playout starvation spans: audible silence gaps (network/generation stall)
    // painted in amber with a diagonal hatch distinct from the red unplayed-tail.
    // The v2+ recorder gap-fills these with zeros so the silence IS in agent.wav.
    for (const seg of model.agentSegments) {
      for (const extent of starvedExtents(seg)) {
        const x0 = xOf(extent.startMs)
        const x1 = xOf(extent.endMs)
        const w = Math.max(2, x1 - x0)
        g.fillStyle = colors.starved
        g.fillRect(x0, LANE_H + RULER_H, w, LANE_H)
        // Diagonal hatching at the opposite angle to the unplayed hatch
        g.strokeStyle = colors.starved
        g.lineWidth = 1
        for (let x = x0; x < x0 + w; x += 6) {
          g.beginPath()
          g.moveTo(x, LANE_H + RULER_H)
          g.lineTo(Math.min(x0 + w, x + 6), LANE_H + RULER_H + LANE_H)
          g.stroke()
        }
      }
    }

    // playhead
    const px = xOf(playheadMs)
    g.fillStyle = colors.playhead
    g.fillRect(px, 0, 1.5, TOTAL_H)
    if (hoverMs !== null) {
      g.fillStyle = colors.ink
      g.globalAlpha = 0.5
      g.fillRect(xOf(hoverMs), 0, 1, TOTAL_H)
      g.globalAlpha = 1
    }
  }, [
    model,
    userSlices,
    userSlicePeaks,
    agentSlices,
    agentSlicePeaks,
    agentPeaks,
    width,
    playheadMs,
    hoverMs,
    colors,
    xOf,
  ])

  const msFromEvent = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0) return 0
    return ((e.clientX - rect.left) / rect.width) * model.durationMs
  }

  const durationSafe = Math.max(1, model.durationMs)

  return (
    <div className="timeline-wrap" ref={wrapRef}>
      <div className="row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
        <span className="lane-label" style={{ color: colors.user }}>
          What the model heard (caller leg, post-channel)
        </span>
        <span className="mono small muted">
          {hoverMs !== null ? fmtMs(hoverMs) : fmtMs(playheadMs)}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        className="timeline-canvas"
        style={{ height: TOTAL_H }}
        role="slider"
        aria-label="Conversation timeline — click to seek"
        aria-valuemin={0}
        aria-valuemax={Math.round(model.durationMs)}
        aria-valuenow={Math.round(playheadMs)}
        aria-valuetext={fmtMs(playheadMs)}
        tabIndex={0}
        onClick={(e) => onSeek(msFromEvent(e))}
        onMouseMove={(e) => setHoverMs(msFromEvent(e))}
        onMouseLeave={() => setHoverMs(null)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowRight') onSeek(Math.min(model.durationMs, playheadMs + 2000))
          if (e.key === 'ArrowLeft') onSeek(Math.max(0, playheadMs - 2000))
        }}
      />
      {/* marker overlay: tool calls + interruptions, positioned on the ruler */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: LANE_H + 22,
          height: RULER_H,
          pointerEvents: 'none',
        }}
      >
        {model.toolMarkers.map((m, i) => (
          <button
            key={`tool-${i}`}
            type="button"
            title={`${m.kind} · ${m.name} @ ${fmtMs(m.busMs)}\n${JSON.stringify(m.payload)}`}
            aria-label={`${m.kind} ${m.name} at ${fmtMs(m.busMs)}`}
            onClick={() => onSeek(m.busMs)}
            style={{
              position: 'absolute',
              left: `calc(${(m.busMs / durationSafe) * 100}% - 5px)`,
              top: 12,
              width: 10,
              height: 10,
              transform: 'rotate(45deg)',
              background:
                m.kind === 'tool_call'
                  ? 'var(--warning)'
                  : m.kind === 'tool_response'
                    ? 'var(--good)'
                    : 'var(--critical)',
              border: '1px solid var(--surface)',
              padding: 0,
              cursor: 'pointer',
              pointerEvents: 'auto',
            }}
          />
        ))}
        {model.interruptions.map((m, i) => {
          const heuristic = m.provenance === 'heuristic'
          const left = `calc(${(m.busMs / durationSafe) * 100}% - 5px)`
          const base = {
            position: 'absolute' as const,
            left,
            top: 0,
            padding: 0,
            cursor: 'pointer',
            pointerEvents: 'auto' as const,
          }
          if (m.kind === 'caller_bargein') {
            const unplayedMs = m.unplayedMs ?? 0
            const suffix = heuristic ? ' (reconstructed — legacy bundle, no cause field)' : ''
            return (
              <button
                key={`intr-${i}`}
                type="button"
                title={`cut at this point — ${fmtMs(unplayedMs)} of buffered audio discarded (contents not captured)${suffix}`}
                aria-label={`Caller barge-in at ${fmtMs(m.busMs)}`}
                onClick={() => onSeek(m.busMs)}
                style={{
                  ...base,
                  width: 0,
                  height: 0,
                  borderLeft: '5px solid transparent',
                  borderRight: '5px solid transparent',
                  borderTop: `9px solid var(--critical)`,
                  background: 'transparent',
                  // Heuristic markers use a dashed border to signal reconstruction.
                  outline: heuristic ? '1.5px dashed var(--critical)' : 'none',
                  outlineOffset: '2px',
                }}
              />
            )
          }
          if (m.kind === 'bench_cut') {
            // Square outline: the eval bench cut the agent (deadline or
            // barge-in backstop), not a genuine caller barge-in. Never hatches.
            return (
              <button
                key={`intr-${i}`}
                type="button"
                title="Bench cut — the eval bench forced a playout stop (deadline or barge-in backstop); this is an eval artifact, not a genuine caller barge-in"
                aria-label={`Bench cut at ${fmtMs(m.busMs)}`}
                onClick={() => onSeek(m.busMs)}
                style={{
                  ...base,
                  width: 9,
                  height: 9,
                  border: '2px solid var(--critical)',
                  borderRadius: 0,
                  background: 'transparent',
                }}
              />
            )
          }
          // model_yield: the Live API server heard the caller while the model
          // was answering; the early answer was cancelled, nothing was cut from
          // the played audio — hollow amber circle, not a red triangle.
          const heuristicSuffix = heuristic
            ? ' (reconstructed — legacy bundle, no cause field)'
            : ''
          return (
            <button
              key={`intr-${i}`}
              type="button"
              title={`Model yielded — it was answering when it heard the caller still speaking; that early answer was cancelled and never played${heuristicSuffix}`}
              aria-label={`Model yielded at ${fmtMs(m.busMs)}`}
              onClick={() => onSeek(m.busMs)}
              style={{
                ...base,
                width: 9,
                height: 9,
                borderRadius: '50%',
                border: `2px ${heuristic ? 'dashed' : 'solid'} var(--warning)`,
                background: 'transparent',
              }}
            />
          )
        })}
      </div>
      {/* Task 5: Unconfirmed delivery span overlay — tooltip buttons over the user lane */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: 0,
          height: LANE_H,
          pointerEvents: 'none',
        }}
      >
        {unconfirmedExtents(model.unconfirmedSpans).map((extent, i) => (
          <button
            key={`unconfirmed-${i}`}
            type="button"
            title="recorded, delivery unconfirmed (session reconnect) — audio was captured but the uplink was down"
            aria-label={`Unconfirmed delivery at ${fmtMs(extent.startMs)}`}
            onClick={() => onSeek(extent.startMs)}
            style={{
              position: 'absolute',
              left: `calc(${(extent.startMs / durationSafe) * 100}%)`,
              width: `calc(${((extent.endMs - extent.startMs) / durationSafe) * 100}%)`,
              top: 0,
              height: LANE_H,
              background: 'transparent',
              border: 'none',
              cursor: 'pointer',
              pointerEvents: 'auto',
              minWidth: 4,
            }}
          />
        ))}
      </div>
      {/* Starvation span overlay: tooltip buttons positioned over the agent lane */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          top: LANE_H + RULER_H,
          height: LANE_H,
          pointerEvents: 'none',
        }}
      >
        {model.agentSegments.flatMap((seg) =>
          starvedExtents(seg).map((extent, i) => {
            // Use this span's own duration (durMs), not the aggregate starvedMs,
            // so each tooltip accurately reflects the individual stall it covers.
            const spanDurMs = seg.starvedSpans[i]?.durMs ?? 0
            return (
              <button
                key={`starved-${seg.index}-${i}`}
                type="button"
                title={`playout starved ${spanDurMs} ms (network/generation stall) — silence was audible`}
                aria-label={`Playout starvation at ${fmtMs(extent.startMs)}`}
                onClick={() => onSeek(extent.startMs)}
                style={{
                  position: 'absolute',
                  left: `calc(${(extent.startMs / durationSafe) * 100}%)`,
                  width: `calc(${((extent.endMs - extent.startMs) / durationSafe) * 100}%)`,
                  top: 0,
                  height: LANE_H,
                  background: 'transparent',
                  border: 'none',
                  cursor: 'pointer',
                  pointerEvents: 'auto',
                  minWidth: 4,
                }}
              />
            )
          }),
        )}
      </div>
      <div className="row" style={{ justifyContent: 'space-between', marginTop: 4 }}>
        <span className="lane-label" style={{ color: colors.agent }}>
          {agentLaneLabel()}
        </span>
        <span className="legend small">
          <span>
            <span className="swatch" style={{ background: 'var(--warning)' }} /> tool call
          </span>
          <span>
            <span className="swatch" style={{ background: 'var(--good)' }} /> tool response
          </span>
          <span>
            <span
              className="swatch"
              style={{
                background: 'transparent',
                width: 0,
                height: 0,
                borderLeft: '5px solid transparent',
                borderRight: '5px solid transparent',
                borderTop: '9px solid var(--critical)',
                display: 'inline-block',
              }}
            />{' '}
            caller barged in / unheard audio
          </span>
          <span>
            <span
              className="swatch"
              style={{
                background: 'transparent',
                border: '2px solid var(--warning)',
                borderRadius: '50%',
              }}
            />{' '}
            model yielded (server)
          </span>
          <span>
            <span
              className="swatch"
              style={{
                background: 'transparent',
                border: '2px solid var(--critical)',
                borderRadius: 0,
              }}
            />{' '}
            bench cut (deadline/backstop)
          </span>
          <span>
            <span
              className="swatch"
              style={{
                background: 'transparent',
                border: '2px dashed var(--warning)',
                borderRadius: '50%',
              }}
            />{' '}
            reconstructed (legacy)
          </span>
          <span>
            <span className="swatch" style={{ background: colors.simBrain }} /> sim brain thinking
          </span>
        </span>
      </div>
    </div>
  )
}
