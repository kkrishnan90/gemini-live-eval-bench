import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useParams } from 'react-router-dom'
import { useAgentConfigs, useTrial, useTrialArtifacts } from '../api/hooks'
import {
  type UserAlignmentTier,
  type WavSlice,
  agentSlices as buildAgentSlices,
  clampSlicesToNextStart,
  computeUserSlicesWithTier,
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
  const agentConfigs = useAgentConfigs()

  /** Resolved model for the trial's agent config (shown as a badge in the header). */
  const trialModel = useMemo(() => {
    const configId = trial.data?.agent_config_id
    if (!configId || !agentConfigs.data) return null
    const envelope = agentConfigs.data.find((e) => e.config.config_id === configId)
    return envelope?.config.model ?? null
  }, [trial.data, agentConfigs.data])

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
  const [buffers, setBuffers] = useState<{
    user: AudioBuffer | null
    agent: AudioBuffer | null
    mix: AudioBuffer | null
  }>({
    user: null,
    agent: null,
    mix: null,
  })
  const [playheadMs, setPlayheadMs] = useState(0)
  const [playing, setPlaying] = useState(false)
  const transportRef = useRef<Transport | null>(null)
  const rafRef = useRef(0)

  useEffect(() => {
    if (!bundle || !model) return
    let cancelled = false
    const ctx = new AudioContext()
    void Promise.all([
      bundle.userWav && isPlayable(bundle.userWav)
        ? decodeWav(bundle.userWav, ctx).catch(() => null)
        : null,
      bundle.agentWav && isPlayable(bundle.agentWav)
        ? decodeWav(bundle.agentWav, ctx).catch(() => null)
        : null,
      // Decode the server-side conversation master (Task 6 output, v2 bundles).
      // Falls back to null silently; Transport will use dual buffers instead.
      bundle.conversationWav && isPlayable(bundle.conversationWav)
        ? decodeWav(bundle.conversationWav, ctx).catch(() => null)
        : null,
    ])
      .then(([user, agent, mix]) => {
        if (!cancelled) setBuffers({ user, agent, mix: mix ?? null })
      })
      .finally(() => {
        void ctx.close()
      })
    return () => {
      cancelled = true
    }
  }, [bundle, model])

  // User lane: 4-tier alignment for legacy bundles (origin / concat / anchored /
  // unaligned). v2 bundles keep the identity slice — user.wav is already
  // bus-aligned and Transport uses the conversation master (mixBuffer).
  // Single source of truth: the same slice array goes to Transport AND
  // WaveformTimeline so the audible and painted positions are identical.
  const { userSlices, userTier } = useMemo((): {
    userSlices: WavSlice[]
    userTier: UserAlignmentTier | undefined
  } => {
    if (!model) return { userSlices: [], userTier: undefined }
    if ((model.formatVersion ?? 0) >= 2) {
      // v2: origin-shifted identity slice for painting; Transport uses mix buffer.
      // WAV t=0 corresponds to bus t=origin, so the slice starts at busStartMs=origin.
      const origin = model.timelineOriginMs ?? 0
      return {
        userSlices: buffers.user
          ? [{ busStartMs: origin, wavStartMs: 0, durationMs: Math.max(0, model.durationMs - origin) }]
          : [],
        userTier: undefined,
      }
    }
    if (!buffers.user) {
      // No audio decoded — fallback; Transport uses whole-buffer scheduling.
      return { userSlices: [], userTier: 'unaligned' }
    }
    // Legacy path: run the 4-tier placement chain from the decoded samples.
    const samples = buffers.user.getChannelData(0)
    const { slices, tier } = computeUserSlicesWithTier(
      samples,
      buffers.user.sampleRate,
      model.userSegments,
      model.durationMs,
      model.timelineOriginMs,
    )
    return { userSlices: slices, userTier: tier }
  }, [model, buffers.user])

  // Compose model with the derived userAlignment so the badge and WaveformTimeline
  // both read the same tier that Transport uses for scheduling. The spread keeps
  // buildTimeline pure — no mutation; just a shallow override for rendering.
  const effectiveModel = useMemo(
    () => (model && userTier !== undefined ? { ...model, userAlignment: userTier } : model),
    [model, userTier],
  )

  // Legacy agent lane: slice the agent.wav per event-log segment so that each
  // slice plays at the exact bus clock position it was originally heard at.
  // v2 bundles use the conversation master (mixBuffer) — no per-slice scheduling.
  // Single source of truth: the same array goes to Transport AND WaveformTimeline
  // so the audible position and the painted position are always identical.
  const agentSlicesForTransport: WavSlice[] = useMemo(() => {
    if (!model || (model.formatVersion ?? 0) >= 2) return []
    return clampSlicesToNextStart(buildAgentSlices(model))
  }, [model])

  useEffect(() => {
    if (!model) return
    transportRef.current?.dispose()
    transportRef.current = new Transport(
      buffers.user,
      buffers.agent,
      model.durationMs,
      {
        onEnded: () => setPlaying(false),
        mixBuffer: buffers.mix,
        // Legacy: schedule the agent lane per event-log slice (exact bus-clock
        // placement). v2 bundles use mixBuffer instead; agentSlicesForTransport
        // is empty for format_version>=2 so the modern path is unaffected.
        agentSlices: agentSlicesForTransport,
        // Legacy user lane: 4-tier clock placement (Task 5). For v2, userSlices
        // is the identity slice — ignored since mixBuffer takes priority.
        userSlices: (model.formatVersion ?? 0) < 2 ? userSlices : [],
        // v2: WAV t=0 corresponds to bus t=timelineOriginMs; correct source
        // offset so audio, events, markers, and painted peaks share one clock.
        // Legacy bundles always use 0 (no correction).
        originMs: (model.formatVersion ?? 0) >= 2 ? (model.timelineOriginMs ?? 0) : 0,
      },
    )
    return () => {
      transportRef.current?.dispose()
      transportRef.current = null
    }
  }, [buffers, model, agentSlicesForTransport, userSlices])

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
          {trialModel && (
            <span
              className="badge mono"
              style={{ marginLeft: 12, fontSize: '0.65em', verticalAlign: 'middle' }}
              aria-label={`model: ${trialModel}`}
            >
              {trialModel}
            </span>
          )}
        </h1>
        <p className="page-lede">
          Replay timeline: what the model heard (top) and what the caller heard (bottom) — with barge-ins,
          tool calls, and any generated audio the caller never heard.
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
      {/* Task 5: uplink receipt honesty — banner when unconfirmed delivery spans exist */}
      {model && model.unconfirmedSpans.length > 0 && (() => {
        const totalMs = model.unconfirmedSpans.reduce((s, sp) => s + sp.durMs, 0)
        return (
          <div
            className="card"
            style={{ borderColor: 'var(--warning)', color: 'var(--warning)' }}
            role="alert"
          >
            {(totalMs / 1000).toFixed(1)} s of caller audio has unconfirmed delivery
            {' '}(recorded during session reconnect — uplink delivery not verified)
          </div>
        )
      })()}

      {model && (
        <>
          <div className="card">
            <div className="transport" style={{ marginBottom: 10 }}>
              <button
                type="button"
                className="btn primary"
                onClick={togglePlay}
                disabled={!buffers.user && !buffers.agent && !buffers.mix}
              >
                {playing ? 'Pause' : 'Play'}
              </button>
              <span className="mono small">
                {fmtMs(playheadMs)} / {fmtMs(model.durationMs)}
              </span>
              {!buffers.user && !buffers.agent && !buffers.mix && (
                <span className="small muted">audio unavailable — timeline still navigable</span>
              )}
              {trialResult && (
                <span className="badge">
                  end: <span className="mono">{trialResult.end_reason}</span>
                </span>
              )}
              {trial.data?.resumed && <span className="badge">resumed session</span>}
              {(model.formatVersion ?? 0) < 2 && (
                <span className="legacy-note">
                  {(effectiveModel ?? model).userAlignment === 'origin' ||
                  (effectiveModel ?? model).userAlignment === 'concat' ||
                  (effectiveModel ?? model).userAlignment === 'anchored'
                    ? 'Legacy recording — timing reconstructed from event log'
                    : 'Legacy recording — replay timing may be approximate'}
                </span>
              )}
            </div>
            <WaveformTimeline
              model={effectiveModel ?? model}
              userBuffer={buffers.user}
              agentBuffer={buffers.agent}
              userSlices={userSlices}
              agentSlices={agentSlicesForTransport}
              playheadMs={playheadMs}
              onSeek={seek}
              dark={dark}
            />
            {buffers.mix && (
              <p className="small muted" style={{ marginTop: 8 }}>
                Diagnostic mix — combines two different ears; not a real acoustic perspective
              </p>
            )}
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
