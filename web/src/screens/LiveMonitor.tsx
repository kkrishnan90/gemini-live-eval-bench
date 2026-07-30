import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { monitorSocketUrl } from '../api/client'
import { useRun, useTrial } from '../api/hooks'
import type { MonitorMessage } from '../api/types'
import { fmtPct } from '../lib/format'
import {
  initialMonitorState,
  monitorCounters,
  monitorReducer,
  type MonitorState,
} from '../lib/monitorReducer'
import { TRIAL_STATE_COLORS, trialStateColor } from '../lib/palette'
import { useIsDark } from '../lib/useIsDark'
import { DEFAULT_THRESHOLDS } from './OnboardingWizard'
import { METRIC_ORDER } from './TrialDrilldown'

/** Once a trial is scored, show pass/fail per metric and the first failing
 *  metric's judge rationale right in the monitor. */
function ScoredTrialSummary({ trialId }: { trialId: string }) {
  const trial = useTrial(trialId)
  const scores = (trial.data?.scores ?? null) as Record<string, unknown> | null
  const rationales = ((scores as { rationales?: Record<string, string> } | null)?.rationales ??
    {}) as Record<string, string>
  const verdicts = METRIC_ORDER.filter((m) => typeof scores?.[m] === 'number').map((metric) => {
    const value = scores![metric] as number
    const tau = DEFAULT_THRESHOLDS[metric] ?? 0.5
    return { metric, pass: value >= tau }
  })
  const firstFailing = verdicts.find((v) => !v.pass) ?? null
  const snippetSource = firstFailing ? rationales[firstFailing.metric] : undefined
  const snippet =
    snippetSource && snippetSource.length > 200 ? `${snippetSource.slice(0, 200)}…` : snippetSource
  return (
    <div className="stack" style={{ gap: 8 }}>
      {trial.isLoading && <p className="small muted">Loading trial scores…</p>}
      {verdicts.length > 0 && (
        <div className="row" style={{ gap: 6 }}>
          {verdicts.map((v) => (
            <span key={v.metric} className={`pass-pill ${v.pass ? 'pass' : 'fail'}`}>
              {v.pass ? '✓' : '✕'} {v.metric}
            </span>
          ))}
        </div>
      )}
      {trial.data && verdicts.length === 0 && (
        <p className="small muted">Scored, but no metric scores attached to this trial yet.</p>
      )}
      {firstFailing && (
        <div className="rationale" style={{ borderTop: 'none', padding: 0 }}>
          <span className="small muted">{firstFailing.metric} — judge rationale: </span>
          {snippet ?? 'No judge rationale recorded for this metric.'}
        </div>
      )}
      <div>
        <Link to={`/trials/${trialId}`} className="btn primary">
          Open the drill-down
        </Link>
      </div>
    </div>
  )
}

/** WS subscription with exponential-backoff reconnect (protocol: monitor.py). */
function useMonitorSocket(runId: string | undefined): MonitorState {
  const [state, dispatch] = useReducer(monitorReducer, initialMonitorState)
  const attemptRef = useRef(0)

  useEffect(() => {
    if (!runId) return
    let ws: WebSocket | null = null
    let timer: ReturnType<typeof setTimeout> | null = null
    let closed = false

    const connect = () => {
      ws = new WebSocket(monitorSocketUrl(runId))
      ws.onopen = () => {
        attemptRef.current = 0
        dispatch({ kind: 'socket', connected: true })
      }
      ws.onmessage = (ev) => {
        try {
          const message = JSON.parse(ev.data as string) as MonitorMessage
          dispatch({ kind: 'message', message, at: Date.now() })
        } catch {
          /* ignore malformed frame */
        }
      }
      ws.onclose = () => {
        dispatch({ kind: 'socket', connected: false })
        if (!closed) {
          const backoff = Math.min(15_000, 500 * 2 ** attemptRef.current++)
          timer = setTimeout(connect, backoff)
        }
      }
      ws.onerror = () => ws?.close()
    }
    connect()
    return () => {
      closed = true
      if (timer) clearTimeout(timer)
      if (ws && ws.readyState === WebSocket.OPEN) ws.send('close')
      ws?.close()
    }
  }, [runId])

  return state
}

export function LiveMonitor() {
  const { runId } = useParams()
  const run = useRun(runId)
  const monitor = useMonitorSocket(runId)
  const dark = useIsDark()
  const [selected, setSelected] = useState<string | null>(null)

  const trialIds = useMemo(() => Object.keys(monitor.states).sort(), [monitor.states])
  const counters = monitorCounters(monitor.states)
  const lastChangeFor = (trialId: string) => monitor.changes.find((c) => c.trial_id === trialId)

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Step 4 · Run in flight</p>
        <h1 className="page-title">
          Live monitor <span className="mono muted">{runId}</span>
        </h1>
        <p className="page-lede">
          One cell per trial, colored by lifecycle state (§5.2). The stream polls trial states every
          2 s server-side; a heartbeat confirms the socket is alive.
        </p>
      </header>

      <div className="row">
        <span className="badge">
          <span
            className="dot"
            style={{ background: monitor.connected ? 'var(--good)' : 'var(--critical)' }}
          />
          {monitor.connected ? 'Stream connected' : 'Reconnecting…'}
        </span>
        {monitor.lastHeartbeatAt && (
          <span className="small muted">
            Last heartbeat {new Date(monitor.lastHeartbeatAt).toLocaleTimeString()} ·{' '}
            {monitor.heartbeatTrials} trials
          </span>
        )}
        <span className="grow" />
        <Link to={`/runs/${runId}/results`} className="btn">
          Open results
        </Link>
      </div>

      <div className="card">
        <div className="cost-strip">
          <div className="stat">
            <div className="value">{counters.total}</div>
            <div className="label">Trials</div>
          </div>
          <div className="stat">
            <div className="value">{counters.running}</div>
            <div className="label">Running</div>
          </div>
          <div className="stat">
            <div className="value">{counters.scored}</div>
            <div className="label">Scored</div>
          </div>
          <div className="stat">
            <div className="value">{fmtPct(run.data?.rerun_rate ?? 0)}</div>
            <div className="label">Rerun rate</div>
          </div>
          <div className="stat">
            <div
              className="value"
              style={{ color: counters.failedInfra ? 'var(--critical)' : undefined }}
            >
              {run.data?.failed_infra ?? counters.failedInfra}
            </div>
            <div className="label">Failed infra</div>
          </div>
        </div>
      </div>

      <div className="card stack" style={{ gap: 12 }}>
        <div className="legend" aria-label="Trial state legend">
          {Object.entries(TRIAL_STATE_COLORS).map(([state, entry]) => (
            <span key={state}>
              <span className="swatch" style={{ background: dark ? entry.dark : entry.light }} />
              {entry.label} ({counters.byState[state] ?? 0})
            </span>
          ))}
        </div>
        {trialIds.length === 0 ? (
          <p className="muted small" style={{ margin: 0 }}>
            No trials in the stream yet — waiting for the snapshot.
          </p>
        ) : (
          <div className="trial-grid" role="listbox" aria-label="Trials by state">
            {trialIds.map((id) => {
              const state = monitor.states[id] ?? 'queued'
              return (
                <button
                  key={id}
                  type="button"
                  role="option"
                  aria-selected={selected === id}
                  className="trial-cell"
                  title={`${id} · ${state}`}
                  style={{
                    background: trialStateColor(state, dark),
                    outline: selected === id ? '2px solid var(--ink)' : undefined,
                  }}
                  onClick={() => setSelected(id)}
                />
              )
            })}
          </div>
        )}
      </div>

      {selected && (
        <div className="card">
          <p className="eyebrow">Trial {selected}</p>
          <p className="small" style={{ margin: '4px 0' }}>
            State: <strong>{monitor.states[selected]}</strong>
            {(() => {
              const change = lastChangeFor(selected)
              return change
                ? ` — last change ${change.previous ?? '∅'} → ${change.state} at ${new Date(change.at).toLocaleTimeString()}`
                : ' — no state change observed this session'
            })()}
          </p>
          {monitor.states[selected] === 'scored' ? (
            <ScoredTrialSummary trialId={selected} />
          ) : (
            <div className="todo-banner">
              Live transcript tail lands with the Phase 12 transcript endpoint; until then this
              panel shows the last observed state change. Once the trial is scored,{' '}
              <Link to={`/trials/${selected}`}>open the drill-down</Link>.
            </div>
          )}
        </div>
      )}
    </div>
  )
}
