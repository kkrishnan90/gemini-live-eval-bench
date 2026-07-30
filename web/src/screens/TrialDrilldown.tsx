import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useParams } from 'react-router-dom'
import { useTrial, useTrialArtifacts } from '../api/hooks'
import {
  agentSlices,
  computeUserSlices,
  silenceRegions,
  speechTimeMs,
  type WavSlice,
} from '../lib/align'
import { fixtureBundle, isPlayable, resolveBundle, type ResolvedBundle } from '../lib/artifacts'
import { fmtInt, fmtMs, fmtPct, fmtUsd } from '../lib/format'
import { buildTimeline } from '../lib/timeline'
import { useIsDark } from '../lib/useIsDark'
import { DEFAULT_RATES } from '../lib/cost'
import {
  decodeWav,
  loadTrialBundle,
  type CompletionReport,
  type TrialBundleData,
} from '../drilldown/loadTrialBundle'
import { Transport } from '../drilldown/Transport'
import { WaveformTimeline } from '../drilldown/WaveformTimeline'
import { DEFAULT_THRESHOLDS } from './OnboardingWizard'

export const METRIC_ORDER = [
  'task_completion',
  'faithfulness',
  'speech_fidelity',
  'turn_taking',
  'progression',
  'conciseness',
] as const

/** Metrics scored by an LLM judge (they carry written rationales). The other
 * two — task_completion and turn_taking — are DETERMINISTIC: computed from
 * the database comparison and the recorded call timing, so their scorecards
 * explain the computation instead of showing a judge quote. */
const JUDGE_METRICS = new Set(['faithfulness', 'speech_fidelity', 'progression', 'conciseness'])

export function diffLine(d: { kind: string; path: string; expected?: unknown; actual?: unknown }): string {
  const exp = JSON.stringify(d.expected)
  const act = JSON.stringify(d.actual)
  if (d.kind === 'removed') return `${d.path} — expected ${exp}, but it was never set`
  if (d.kind === 'added') return `${d.path} — unexpectedly set to ${act}`
  return `${d.path} — expected ${exp}, got ${act}`
}

function DeterministicExplanation({
  metric,
  pass,
  completion,
  turnGaps,
}: {
  metric: string
  pass: boolean
  completion: CompletionReport | null
  turnGaps: number[] | null
}) {
  if (metric === 'task_completion') {
    return (
      <div className="stack" style={{ gap: 6 }}>
        <p style={{ margin: 0 }}>
          Deterministic check — no judge involved. The score is 1 only when the database at the
          end of the call exactly matches the expected outcome (the scenario&apos;s
          &ldquo;definition of done&rdquo;).
        </p>
        {completion === null ? (
          <p className="muted small" style={{ margin: 0 }}>
            Comparison details load with the trial bundle.
          </p>
        ) : completion.diffs.length === 0 ? (
          <p style={{ margin: 0 }}>Every expected change was made — the states match exactly.</p>
        ) : (
          <>
            <p style={{ margin: 0 }}>
              {completion.diffs.length} difference{completion.diffs.length === 1 ? '' : 's'}{' '}
              between what the call produced and what was expected:
            </p>
            <ul className="small mono" style={{ margin: 0, paddingLeft: 18 }}>
              {completion.diffs.slice(0, 6).map((d, i) => (
                <li key={i}>{diffLine(d)}</li>
              ))}
              {completion.diffs.length > 6 && (
                <li>…and {completion.diffs.length - 6} more (full diff in the panel below)</li>
              )}
            </ul>
          </>
        )}
      </div>
    )
  }
  const gaps = turnGaps ?? []
  const mean = gaps.length ? gaps.reduce((a, b) => a + b, 0) / gaps.length : null
  const worst = gaps.length ? Math.max(...gaps) : null
  return (
    <div className="stack" style={{ gap: 6 }}>
      <p style={{ margin: 0 }}>
        Deterministic check — no judge involved. Computed from the recorded timing of the call:
        how quickly the agent answered after the caller stopped, whether it talked over the
        caller, and how it recovered after interruptions.
        {!pass && ' The measured timing fell below the threshold for this trial.'}
      </p>
      {mean !== null && (
        <p className="muted small" style={{ margin: 0 }}>
          Agent response time in this call: {(mean / 1000).toFixed(2)}s on average, worst{' '}
          {((worst ?? 0) / 1000).toFixed(2)}s.
        </p>
      )}
    </div>
  )
}

function Scorecards({
  scores,
  rationales,
  thresholds,
  gate,
  completion,
  turnGaps,
}: {
  scores: Record<string, number | null>
  rationales: Record<string, string>
  thresholds: Record<string, number>
  gate: Record<string, unknown> | null
  completion: CompletionReport | null
  turnGaps: number[] | null
}) {
  return (
    <div className="stack" style={{ gap: 8 }}>
      {METRIC_ORDER.map((metric) => {
        const value = scores[metric]
        const tau = thresholds[metric] ?? DEFAULT_THRESHOLDS[metric] ?? 0.5
        const scored = value !== null && value !== undefined
        const pass = scored && value >= tau
        const judged = JUDGE_METRICS.has(metric)
        return (
          // Failing metrics open by default: the rationale is the answer to
          // "why did this trial fail", so it should not hide behind a click.
          <details key={metric} className="scorecard" open={scored && !pass}>
            <summary>
              <span className="mono grow">{metric}</span>
              {!judged && <span className="muted small">deterministic</span>}
              <span className="mono">{scored ? value.toFixed(2) : '—'}</span>
              <span className="muted small">τ {tau}</span>
              {scored && (
                <span className={`pass-pill ${pass ? 'pass' : 'fail'}`}>
                  {pass ? 'PASS' : 'FAIL'}
                </span>
              )}
            </summary>
            <div className="rationale">
              {judged ? (
                (rationales[metric] ??
                "The judge's written reasoning wasn't recorded for this trial.")
              ) : (
                <DeterministicExplanation
                  metric={metric}
                  pass={pass}
                  completion={completion}
                  turnGaps={turnGaps}
                />
              )}
            </div>
          </details>
        )
      })}
      <details className="scorecard">
        <summary>
          <span className="mono grow">validation gate report</span>
          <span className="muted small">§8 — simulator validated before scoring</span>
        </summary>
        <div className="rationale">
          {gate ? (
            <pre className="code" style={{ maxHeight: 240 }}>
              {JSON.stringify(gate, null, 2)}
            </pre>
          ) : (
            'No gate report attached to this trial.'
          )}
        </div>
      </details>
    </div>
  )
}

function estimateTrialCost(input: number, output: number): number {
  return (
    (input / 1e6) * DEFAULT_RATES.live_input_usd_per_1m_tokens +
    (output / 1e6) * DEFAULT_RATES.live_output_usd_per_1m_tokens
  )
}

export function TrialDrilldown({ fixtureMode = false }: { fixtureMode?: boolean }) {
  const params = useParams()
  const trialId = fixtureMode ? (params.bundle ?? '') : (params.trialId ?? '')
  const dark = useIsDark()

  // API mode: trial row + artifact links; fixture mode: static /artifacts paths.
  const trial = useTrial(fixtureMode ? undefined : trialId)
  const artifactLinks = useTrialArtifacts(fixtureMode ? undefined : trialId)

  const bundle: ResolvedBundle | null = useMemo(() => {
    if (fixtureMode) return fixtureBundle(trialId)
    if (artifactLinks.data) return resolveBundle(artifactLinks.data.links)
    return null
  }, [fixtureMode, trialId, artifactLinks.data])

  const data = useQuery<TrialBundleData>({
    // Signed URLs rotate when the artifact-links query refetches; keying on
    // one of them re-fetches the bundle with live links instead of reusing a
    // bundle attempt made with expired ones.
    queryKey: ['bundle', trialId, fixtureMode, bundle?.userWav ?? ''],
    queryFn: () => loadTrialBundle(bundle!),
    enabled: !!bundle,
    staleTime: Infinity,
  })

  const model = useMemo(
    () =>
      data.data
        ? buildTimeline(data.data.manifest, data.data.busEvents, data.data.auditEvents)
        : null,
    [data.data],
  )

  // audio decode + transport
  const [buffers, setBuffers] = useState<{ user: AudioBuffer | null; agent: AudioBuffer | null }>({
    user: null,
    agent: null,
  })
  const [playheadMs, setPlayheadMs] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [skipSilences, setSkipSilences] = useState(true)
  const transportRef = useRef<Transport | null>(null)
  const rafRef = useRef(0)

  useEffect(() => {
    if (!bundle || !model) return
    let cancelled = false
    const ctx = new AudioContext()
    void Promise.all([
      bundle.userWav && isPlayable(bundle.userWav) ? decodeWav(bundle.userWav, ctx) : null,
      bundle.agentWav && isPlayable(bundle.agentWav) ? decodeWav(bundle.agentWav, ctx) : null,
    ]).then(([user, agent]) => {
      void ctx.close()
      if (!cancelled) setBuffers({ user, agent })
    })
    return () => {
      cancelled = true
    }
  }, [bundle, model])

  // User-lane alignment: same slices drive the Transport scheduler and the
  // waveform painting, so audible position == painted playhead (legacy WAVs
  // drift behind bus time; see lib/align.ts).
  const userSlices: WavSlice[] = useMemo(() => {
    if (!model) return []
    if (!buffers.user) return []
    const originMs = data.data?.manifest?.channels.user.timeline_origin_ms ?? null
    return computeUserSlices(
      buffers.user.getChannelData(0),
      buffers.user.sampleRate,
      model.userSegments,
      model.durationMs,
      typeof originMs === 'number' ? originMs : null,
    )
  }, [buffers.user, model, data.data])

  const silence = useMemo(() => (model ? silenceRegions(model) : []), [model])
  const speechMs = useMemo(() => (model ? speechTimeMs(model) : 0), [model])

  const skipRef = useRef(skipSilences)
  skipRef.current = skipSilences

  useEffect(() => {
    if (!model) return
    transportRef.current?.dispose()
    transportRef.current = new Transport(
      buffers.user,
      buffers.agent,
      userSlices,
      agentSlices(model),
      silence,
      model.durationMs,
      { skipSilences: skipRef.current, onEnded: () => setPlaying(false) },
    )
    return () => {
      transportRef.current?.dispose()
      transportRef.current = null
    }
  }, [buffers, model, userSlices, silence])

  useEffect(() => {
    if (transportRef.current) transportRef.current.skipSilences = skipSilences
  }, [skipSilences])

  useEffect(() => {
    if (!playing) return
    const tick = () => {
      const t = transportRef.current
      if (t) setPlayheadMs(t.positionMs())
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafRef.current)
  }, [playing])

  const togglePlay = () => {
    const t = transportRef.current
    if (!t) return
    if (t.playing) {
      t.pause()
      setPlayheadMs(t.positionMs())
      setPlaying(false)
    } else {
      t.play(playheadMs >= (model?.durationMs ?? 0) - 50 ? 0 : playheadMs)
      setPlaying(true)
    }
  }

  const seek = (busMs: number) => {
    transportRef.current?.seek(busMs)
    setPlayheadMs(busMs)
  }

  // scores: API trial row when present; fixture falls back to deterministic
  // task completion from completion.json + trial_result.json.
  const completion = data.data?.completion ?? null
  const trialResult = data.data?.trialResult ?? null
  const scores: Record<string, number | null> = useMemo(() => {
    const s = (trial.data?.scores ?? {}) as Record<string, unknown>
    const out: Record<string, number | null> = {}
    for (const m of METRIC_ORDER) out[m] = typeof s[m] === 'number' ? (s[m] as number) : null
    if (out.task_completion === null && completion) out.task_completion = completion.score
    return out
  }, [trial.data, completion])
  // Agent response gaps (caller stops -> agent starts), for the turn-taking
  // scorecard's deterministic explanation.
  const turnGaps = useMemo(() => {
    if (!model) return null
    const gaps: number[] = []
    for (const seg of model.agentSegments) {
      const prevUserEnd = model.userSegments
        .map((u) => u.busEndMs)
        .filter((end) => end <= seg.busStartMs)
        .at(-1)
      if (prevUserEnd === undefined) continue
      const gap = seg.busStartMs - prevUserEnd
      if (gap >= 0 && gap < 30_000) gaps.push(gap)
    }
    return gaps
  }, [model])

  const rationales = useMemo(
    () =>
      ((trial.data?.scores as { rationales?: Record<string, string> } | null)?.rationales ??
        {}) as Record<string, string>,
    [trial.data],
  )

  const usage = (trial.data?.usage ?? trialResult?.usage ?? null) as {
    input_tokens?: number
    output_tokens?: number
    total_tokens?: number
    cost_usd?: number
  } | null

  const current = model?.transcript.filter((t) => t.busMs <= playheadMs).at(-1) ?? null

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Step 6 · Why it broke {fixtureMode && '· fixture demo mode'}</p>
        <h1 className="page-title">
          Trial drill-down <span className="mono muted">{trialId}</span>
        </h1>
        <p className="page-lede">
          Both channels of the call on one clock: what the caller said (top) and what they actually
          heard (bottom) — with the barge-ins, the tool calls, and the audio the model generated but
          nobody ever heard.
        </p>
      </header>

      {trial.isError && !fixtureMode && (
        <div className="card">
          Trial not found on the API. Check that the trial belongs to a retained evaluation run.
        </div>
      )}
      {data.isLoading && <p className="muted">Loading artifact bundle…</p>}
      {data.data && !model?.userSegments.length && !model?.agentSegments.length && (
        <div className="card">
          No bus events found in this bundle — check the artifact links (
          <span className="mono">{bundle?.busEvents}</span>).
        </div>
      )}

      {model && (
        <>
          <div className="card">
            <div className="transport" style={{ marginBottom: 10 }}>
              <button
                type="button"
                className="btn primary"
                onClick={togglePlay}
                disabled={!buffers.user && !buffers.agent}
              >
                {playing ? 'Pause' : 'Play'}
              </button>
              <span className="mono small">
                {fmtMs(playheadMs)} / {fmtMs(model.durationMs)}
              </span>
              <label className="small" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={skipSilences}
                  onChange={(e) => setSkipSilences(e.target.checked)}
                />
                Skip long pauses (agent thinking time)
              </label>
              <span className="small muted mono">
                speech {fmtMs(speechMs)} of {fmtMs(model.durationMs)} total
              </span>
              {!buffers.user && !buffers.agent && (
                <span className="small muted">audio unavailable — timeline still navigable</span>
              )}
              {trialResult && (
                <span className="badge">
                  end: <span className="mono">{trialResult.end_reason}</span>
                </span>
              )}
              {trial.data?.resumed && <span className="badge">resumed session</span>}
            </div>
            <WaveformTimeline
              model={model}
              userBuffer={buffers.user}
              agentBuffer={buffers.agent}
              userSlices={userSlices}
              playheadMs={playheadMs}
              onSeek={seek}
              dark={dark}
            />
          </div>

          <div className="two-col">
            <div className="card">
              <p className="eyebrow">Transcript · synced to playhead</p>
              <div className="transcript">
                {model.transcript.map((entry, i) => (
                  <div
                    key={i}
                    role="button"
                    tabIndex={0}
                    className={`utterance ${entry.speaker}${entry === current ? ' current' : ''}`}
                    onClick={() => seek(entry.busMs)}
                    onKeyDown={(e) => e.key === 'Enter' && seek(entry.busMs)}
                  >
                    <div className="meta">
                      <span>{fmtMs(entry.busMs)}</span>
                      <span>
                        {entry.speaker === 'user'
                          ? entry.kind === 'heard'
                            ? 'user · as heard by the agent'
                            : 'user · script (no transcription received)'
                          : 'agent · output transcription'}
                      </span>
                      {entry.turn !== null && <span>turn {entry.turn}</span>}
                    </div>
                    {entry.text}
                    {entry.scriptText !== null && (
                      <details
                        className="small muted"
                        onClick={(e) => e.stopPropagation()}
                        onKeyDown={(e) => e.stopPropagation()}
                      >
                        <summary>script differs</summary>
                        script: {entry.scriptText}
                      </details>
                    )}
                  </div>
                ))}
              </div>
            </div>

            <div className="stack">
              <div className="card">
                <p className="eyebrow">Metric scorecards</p>
                <Scorecards
                  scores={scores}
                  rationales={rationales}
                  thresholds={DEFAULT_THRESHOLDS}
                  gate={(trial.data?.gate ?? null) as Record<string, unknown> | null}
                  completion={completion}
                  turnGaps={turnGaps}
                />
              </div>

              {completion && (
                <div className="card">
                  <p className="eyebrow">Task completion · DB diff vs ground truth</p>
                  <p className="small" style={{ margin: '4px 0' }}>
                    hash{' '}
                    <span className={`pass-pill ${completion.score === 1 ? 'pass' : 'fail'}`}>
                      {completion.score === 1 ? 'MATCH' : 'MISMATCH'}
                    </span>{' '}
                    <span className="mono muted">{completion.hash_actual.slice(0, 12)}…</span>
                  </p>
                  {completion.diffs.length === 0 ? (
                    <p className="small muted">Final DB is byte-identical to ground truth.</p>
                  ) : (
                    <table className="data">
                      <thead>
                        <tr>
                          <th>Kind</th>
                          <th>Path</th>
                          <th>Expected</th>
                          <th>Actual</th>
                        </tr>
                      </thead>
                      <tbody>
                        {completion.diffs.map((d, i) => (
                          <tr key={i} className="diff-changed">
                            <td>{d.kind}</td>
                            <td className="mono">{d.path}</td>
                            <td className="mono">{JSON.stringify(d.expected)}</td>
                            <td className="mono">{JSON.stringify(d.actual)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              )}

              {trialResult?.tool_validity && (
                <div className="card">
                  <p className="eyebrow">Tool call validity (§9.7)</p>
                  <div className="row small mono">
                    {Object.entries(trialResult.tool_validity.counts).map(([k, v]) => (
                      <span
                        key={k}
                        className="badge"
                        style={v > 0 && k !== 'valid' ? { color: 'var(--critical)' } : undefined}
                      >
                        {k}: {v}
                      </span>
                    ))}
                    <span className="badge">
                      valid ratio {fmtPct(trialResult.tool_validity.valid_ratio)}
                    </span>
                  </div>
                </div>
              )}

              {usage && (
                <div className="card">
                  <p className="eyebrow">Usage & cost</p>
                  <div className="cost-strip">
                    <div className="stat">
                      <div className="value">{fmtInt(usage.input_tokens ?? 0)}</div>
                      <div className="label">Input tokens</div>
                    </div>
                    <div className="stat">
                      <div className="value">{fmtInt(usage.output_tokens ?? 0)}</div>
                      <div className="label">Output tokens</div>
                    </div>
                    <div className="stat">
                      <div className="value">
                        {fmtUsd(
                          usage.cost_usd ??
                            estimateTrialCost(usage.input_tokens ?? 0, usage.output_tokens ?? 0),
                        )}
                      </div>
                      <div className="label">
                        {usage.cost_usd ? 'Metered cost' : 'Est. cost (rate card)'}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
