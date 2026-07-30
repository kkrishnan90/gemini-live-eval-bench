import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ApiError } from '../api/client'
import { useAgentConfigs, useCreateRun, useScenarios } from '../api/hooks'
import type { Run, RunCreatedResponse } from '../api/types'
import { estimateRun } from '../lib/cost'
import { fmtInt, fmtUsd } from '../lib/format'
import { DEFAULT_THRESHOLDS } from './OnboardingWizard'

/** Built-in perturbation axes (§4.2 defaults / §11). */
const PERTURBATIONS = [
  { id: 'noise-cafe-10db', label: 'Noise · café @10 dB SNR', axis: 'acoustic' },
  {
    id: 'noise-traffic-in-10db',
    label: 'Noise · Indian street traffic, honking @10 dB SNR',
    axis: 'acoustic',
  },
  { id: 'noise-crowd-10db', label: 'Noise · crowded-place chatter @10 dB SNR', axis: 'acoustic' },
  { id: 'telephony-mulaw', label: 'Degradation · 8 kHz μ-law', axis: 'acoustic' },
  { id: 'bargein-p1', label: 'Barge-in · every eligible turn', axis: 'behavioral' },
  {
    id: 'bargein-early',
    label: 'Barge-in · early — cuts the model mid-generation',
    axis: 'behavioral',
  },
  { id: 'combined-cafe10-mulaw', label: 'Combined · café noise + μ-law', axis: 'composed' },
]

/** Default run ids must be unique per submission, not per day: date + UTC
 * time + a short random suffix (two same-second creators still diverge). */
export function freshRunId(): string {
  const iso = new Date().toISOString()
  const stamp = `${iso.slice(0, 10)}-${iso.slice(11, 19).replace(/:/g, '')}`
  const suffix = Math.random().toString(36).slice(2, 5)
  return `run-${stamp}-${suffix}`
}

export function RunDesigner() {
  const scenarios = useScenarios('approved')
  const agentConfigs = useAgentConfigs()
  const createRun = useCreateRun()
  const navigate = useNavigate()

  const [runId, setRunId] = useState(freshRunId)
  const [selectedConfigs, setSelectedConfigs] = useState<Set<string>>(new Set())
  const [selectedScenarios, setSelectedScenarios] = useState<Set<string>>(new Set())
  const [selectedPerts, setSelectedPerts] = useState<Set<string>>(new Set())
  const [kClean, setKClean] = useState(5)
  const [kPert, setKPert] = useState(3)
  const [avgMinutes, setAvgMinutes] = useState(4)
  const [created, setCreated] = useState<RunCreatedResponse | null>(null)

  const configIds = [...selectedConfigs]

  const estimate = useMemo(
    () =>
      estimateRun({
        nScenarios: selectedScenarios.size,
        kClean,
        nPerturbations: selectedPerts.size,
        kPert,
        avgMinutes,
        nConfigs: Math.max(1, configIds.length),
      }),
    [selectedScenarios, selectedPerts, kClean, kPert, avgMinutes, configIds.length],
  )

  const toggle = (set: Set<string>, id: string, apply: (s: Set<string>) => void) => {
    const next = new Set(set)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    apply(next)
  }

  const launch = (doLaunch: boolean) => {
    const run: Run = {
      run_id: runId,
      agent_config_ids: configIds,
      scenario_set: [...selectedScenarios],
      perturbations: [...selectedPerts],
      k_clean: kClean,
      k_perturbed: kPert,
      thresholds: { ...DEFAULT_THRESHOLDS },
      estimates: { trials: 0, cost_usd: 0, wall_clock_minutes: null },
      metadata: { avg_minutes: avgMinutes, created_via: 'web' },
    }
    createRun.mutate(
      {
        run,
        launch: doLaunch,
        agentConfigs: (agentConfigs.data ?? [])
          .filter((entry) => selectedConfigs.has(entry.config.config_id))
          .map((entry) => entry.config),
      },
      {
        onSuccess: (res) => {
          setCreated(res)
          // Next design from this screen must not reuse the consumed id.
          setRunId(freshRunId())
          if (doLaunch) navigate(`/runs/${res.run_id}/monitor`)
        },
        onError: (err) => {
          // 409 = duplicate run id: mint a fresh one so a straight retry works.
          if (err instanceof ApiError && err.status === 409) setRunId(freshRunId())
        },
      },
    )
  }

  const isConflict = createRun.error instanceof ApiError && createRun.error.status === 409

  const matrixValid = runId.trim() && configIds.length > 0 && selectedScenarios.size > 0

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Step 3 · Configs × scenarios × perturbations × k</p>
        <h1 className="page-title">Run designer</h1>
        <p className="page-lede">
          Build the trial matrix and see its price move as you toggle axes. Clean condition defaults
          to k=5; each perturbation runs k=3 on the same scenario subset across all configs so
          sampling noise cancels in comparisons.
        </p>
      </header>

      <div className="matrix">
        <div className="card">
          <p className="eyebrow">Run</p>
          <label className="field">
            <span>run_id</span>
            <input
              type="text"
              className="mono"
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
            />
          </label>
          <div className="field">
            <span>Agent configs</span>
            {agentConfigs.isLoading && <span className="small muted">Loading configs…</span>}
            {agentConfigs.isError && (
              <span className="small field-error">Could not load agent configs.</span>
            )}
            {agentConfigs.data?.length === 0 && (
              <span className="small muted">No stored configs are available.</span>
            )}
            <div className="checklist">
              {agentConfigs.data?.map(({ config }) => (
                <label key={config.config_id}>
                  <input
                    type="checkbox"
                    checked={selectedConfigs.has(config.config_id)}
                    onChange={() => toggle(selectedConfigs, config.config_id, setSelectedConfigs)}
                  />
                  <span className="mono">{config.config_id}</span>
                  <span className="muted small">
                    {config.language} · {config.voice}
                  </span>
                </label>
              ))}
            </div>
          </div>
          <div className="row">
            <label className="field">
              <span>k clean</span>
              <input
                type="number"
                min={1}
                value={kClean}
                onChange={(e) => setKClean(Math.max(1, Number(e.target.value)))}
              />
            </label>
            <label className="field">
              <span>k perturbed</span>
              <input
                type="number"
                min={1}
                value={kPert}
                onChange={(e) => setKPert(Math.max(1, Number(e.target.value)))}
              />
            </label>
            <label className="field">
              <span>Avg minutes / trial</span>
              <input
                type="number"
                min={0.5}
                step={0.5}
                value={avgMinutes}
                onChange={(e) => setAvgMinutes(Math.max(0.5, Number(e.target.value)))}
              />
            </label>
          </div>
        </div>

        <div className="card">
          <p className="eyebrow">Scenario set (approved only)</p>
          {scenarios.isLoading && <p className="muted small">Loading approved scenarios…</p>}
          {scenarios.isError && (
            <p className="small field-error">Could not load scenarios from the API.</p>
          )}
          {scenarios.data && scenarios.data.length === 0 && (
            <p className="small muted">
              No approved scenarios yet — approve some in the <Link to="/scenarios">studio</Link>.
            </p>
          )}
          {scenarios.data && scenarios.data.length > 0 && (
            <>
              <div className="row small" style={{ marginBottom: 6 }}>
                <button
                  type="button"
                  className="btn"
                  onClick={() =>
                    setSelectedScenarios(new Set(scenarios.data.map((e) => e.scenario.scenario_id)))
                  }
                >
                  Select all
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => setSelectedScenarios(new Set())}
                >
                  Clear
                </button>
                <span className="muted">{selectedScenarios.size} selected</span>
              </div>
              <div className="checklist">
                {scenarios.data.map((e) => (
                  <label key={e.scenario.scenario_id}>
                    <input
                      type="checkbox"
                      checked={selectedScenarios.has(e.scenario.scenario_id)}
                      onChange={() =>
                        toggle(selectedScenarios, e.scenario.scenario_id, setSelectedScenarios)
                      }
                    />
                    <span className="mono">{e.scenario.scenario_id}</span>
                    <span className="muted">· {e.scenario.intent_type}</span>
                  </label>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="card">
          <p className="eyebrow">Perturbations (each × k perturbed)</p>
          <div className="checklist">
            {PERTURBATIONS.map((p) => (
              <label key={p.id}>
                <input
                  type="checkbox"
                  checked={selectedPerts.has(p.id)}
                  onChange={() => toggle(selectedPerts, p.id, setSelectedPerts)}
                />
                {p.label}
                <span className="muted">· {p.axis}</span>
              </label>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <p className="eyebrow">Live estimate — client mirror of the §15 formula</p>
        <div className="cost-strip">
          <div className="stat">
            <div className="value">{fmtInt(estimate.trials)}</div>
            <div className="label">Planned trials</div>
          </div>
          <div className="stat">
            <div className="value">{fmtInt(estimate.expected_trials)}</div>
            <div className="label">Expected incl. reruns</div>
          </div>
          <div className="stat">
            <div className="value">{fmtInt(estimate.total_minutes)}</div>
            <div className="label">Audio minutes</div>
          </div>
          <div className="stat">
            <div className="value">{fmtUsd(estimate.total_usd)}</div>
            <div className="label">Estimated cost</div>
          </div>
        </div>
        <p className="small muted" style={{ marginBottom: 0 }}>
          Live {fmtUsd(estimate.live_usd)} · simulator {fmtUsd(estimate.sim_usd)} · judges{' '}
          {fmtUsd(estimate.judge_usd)} — placeholder rate card; the server estimate returned at
          creation is authoritative.
        </p>
      </div>

      <div className="row">
        <button
          type="button"
          className="btn"
          disabled={!matrixValid || createRun.isPending}
          onClick={() => launch(false)}
        >
          Create without launching
        </button>
        <button
          type="button"
          className="btn primary"
          disabled={!matrixValid || createRun.isPending}
          onClick={() => launch(true)}
        >
          Launch run
        </button>
        {!matrixValid && (
          <span className="small muted">
            Pick at least one config and one scenario to continue.
          </span>
        )}
      </div>

      {createRun.isError && (
        <div className="callout" role="alert" style={{ borderLeftColor: 'var(--critical)' }}>
          <strong>Run creation failed.</strong>
          <div className="small">
            {isConflict
              ? 'That run id already exists — the id must be unique. A fresh one has been generated; just press Launch again.'
              : String(createRun.error)}
          </div>
        </div>
      )}

      {created && (
        <div className="callout" role="status">
          <strong>
            Run {created.run_id} created — {created.trials_planned} trials planned
            {created.launched ? ', launching now.' : ' (not launched).'}
          </strong>
          <div className="small">
            Server estimate: {fmtUsd(created.estimate.total_usd)} total (
            {fmtInt(created.estimate.billed_input_tokens_per_trial)} billed input tokens/trial) —{' '}
            <Link to={`/runs/${created.run_id}/monitor`}>open the monitor</Link>.
          </div>
        </div>
      )}
    </div>
  )
}
