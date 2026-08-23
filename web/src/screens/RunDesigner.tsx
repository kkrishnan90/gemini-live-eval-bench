import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ApiError } from '../api/client'
import { useAgentConfigs, useCreateRun, useScenarios } from '../api/hooks'
import {
  CONDITION_EVIDENCE_CONTRACT_VERSIONS,
  CONDITION_EVIDENCE_EQUIVALENCE_TABLE_VERSION,
  CONDITION_EVIDENCE_MATCHER_VERSION,
  DEFAULT_SIMULATOR_CONFIG,
  SIMULATOR_LIVE_MODEL,
  VERTEX_LIVE_VOICES,
  type Run,
  type RunCreatedResponse,
  type SimulatorBackend,
  type SimulatorConfig,
  type SimulatorInteractionMode,
  type SimulatorVadMode,
  type VertexLiveVoice,
} from '../api/types'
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
  {
    id: 'echo-handset-28db',
    label: 'Echo · handset feedback at −28 dB (VAD stress)',
    axis: 'acoustic',
  },
  {
    id: 'bargein-natural-p20',
    label: 'Barge-in · natural — 20% chance, maximum once per call',
    axis: 'behavioral',
  },
  {
    id: 'bargein-p1',
    label: 'Stress test · barge-in on every eligible turn',
    axis: 'behavioral',
  },
  {
    id: 'bargein-early',
    label: 'Stress test · early barge-in on every turn — truncates generation',
    axis: 'behavioral',
  },
  { id: 'combined-cafe10-mulaw', label: 'Combined · café noise + μ-law', axis: 'composed' },
]

export const LIVE_EXPERIMENTAL_SIMULATOR_RELEASE = 'vertex-live-native-v1' as const

/** Default run ids must be unique per submission, not per day: date + UTC
 * time + a short random suffix (two same-second creators still diverge). */
export function freshRunId(): string {
  const iso = new Date().toISOString()
  const stamp = `${iso.slice(0, 10)}-${iso.slice(11, 19).replace(/:/g, '')}`
  const suffix = Math.random().toString(36).slice(2, 5)
  return `run-${stamp}-${suffix}`
}

export function simulatorConfigForBackend(backend: SimulatorBackend): SimulatorConfig {
  if (backend === 'gemini_tts') {
    return {
      ...DEFAULT_SIMULATOR_CONFIG,
      feature_flags: { ...DEFAULT_SIMULATOR_CONFIG.feature_flags },
    }
  }
  return {
    ...DEFAULT_SIMULATOR_CONFIG,
    backend,
    state_driver: 'function_tool',
    condition_evidence_mode: 'model_claim_experimental',
    evidence_contract_version: CONDITION_EVIDENCE_CONTRACT_VERSIONS.model_claim_experimental,
    simulator_release: LIVE_EXPERIMENTAL_SIMULATOR_RELEASE,
    feature_flags: {
      ...DEFAULT_SIMULATOR_CONFIG.feature_flags,
      live_native_enabled: true,
      transactional_prefetch_enabled: false,
    },
  }
}

/** Fail closed when a future draft-restore path supplies stale simulator state.
 * The current designer has no persistence, but every initialization/backend
 * switch already passes through this boundary. */
export function normalizeSimulatorConfigForDesigner(
  candidate: Pick<SimulatorConfig, 'backend'> | null | undefined,
): SimulatorConfig {
  return simulatorConfigForBackend(
    candidate?.backend === 'gemini_live_native' ? 'gemini_live_native' : 'gemini_tts',
  )
}

export function withInteractionMode(
  config: SimulatorConfig,
  interaction_mode: SimulatorInteractionMode,
): SimulatorConfig {
  const naturalistic = interaction_mode === 'naturalistic'
  return {
    ...config,
    interaction_mode,
    vad_mode: naturalistic ? 'automatic' : 'explicit',
    affective_dialog: naturalistic ? config.affective_dialog : false,
    proactive_audio: naturalistic ? config.proactive_audio : false,
    feature_flags: naturalistic
      ? config.feature_flags
      : {
          ...config.feature_flags,
          affective_dialog_enabled: false,
          proactive_audio_enabled: false,
        },
  }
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
  const [simulatorConfig, setSimulatorConfig] = useState<SimulatorConfig>(() =>
    normalizeSimulatorConfigForDesigner(DEFAULT_SIMULATOR_CONFIG),
  )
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
        simulatorBackend: simulatorConfig.backend,
      }),
    [
      selectedScenarios,
      selectedPerts,
      kClean,
      kPert,
      avgMinutes,
      configIds.length,
      simulatorConfig.backend,
    ],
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
      simulator_config: simulatorConfig,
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
  const naturalisticUnqualified =
    simulatorConfig.backend === 'gemini_live_native' &&
    simulatorConfig.interaction_mode === 'naturalistic'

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

        <div className="card" aria-label="Caller simulator">
          <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
            <p className="eyebrow" style={{ margin: 0 }}>
              Caller simulator
            </p>
            <span className="badge">Vertex AI · official model</span>
          </div>
          <label className="field">
            <span>Simulator backend</span>
            <select
              aria-label="Simulator backend"
              value={simulatorConfig.backend}
              onChange={(e) =>
                setSimulatorConfig(
                  normalizeSimulatorConfigForDesigner({
                    backend: e.target.value as SimulatorBackend,
                  }),
                )
              }
            >
              <option value="gemini_tts">Gemini TTS · legacy control</option>
              <option value="gemini_live_native">Gemini Live native · experimental</option>
            </select>
          </label>
          <label className="field">
            <span>Simulator model</span>
            <input
              aria-label="Simulator model"
              className="mono"
              value={SIMULATOR_LIVE_MODEL}
              readOnly
            />
          </label>
          <div className="row">
            <label className="field grow">
              <span>Caller voice</span>
              <select
                aria-label="Caller voice"
                value={simulatorConfig.voice}
                onChange={(e) =>
                  setSimulatorConfig((current) => ({
                    ...current,
                    voice: e.target.value as VertexLiveVoice,
                  }))
                }
              >
                {VERTEX_LIVE_VOICES.map((voice) => (
                  <option key={voice} value={voice}>
                    {voice}
                  </option>
                ))}
              </select>
            </label>
            <label className="field grow">
              <span>Caller language</span>
              <input
                aria-label="Caller language"
                value={simulatorConfig.language_code}
                onChange={(e) =>
                  setSimulatorConfig((current) => ({
                    ...current,
                    language_code: e.target.value,
                  }))
                }
              />
            </label>
          </div>
          <div className="row">
            <label className="field grow">
              <span>Interaction mode</span>
              <select
                aria-label="Interaction mode"
                value={simulatorConfig.interaction_mode}
                disabled={simulatorConfig.backend === 'gemini_tts'}
                onChange={(e) =>
                  setSimulatorConfig((current) =>
                    withInteractionMode(current, e.target.value as SimulatorInteractionMode),
                  )
                }
              >
                <option value="controlled">Controlled · reproducible</option>
                <option value="naturalistic">Naturalistic · unqualified preview</option>
              </select>
            </label>
            <label className="field grow">
              <span>VAD mode</span>
              <select
                aria-label="Simulator VAD mode"
                value={simulatorConfig.vad_mode}
                disabled={simulatorConfig.backend === 'gemini_tts'}
                onChange={(e) => {
                  const vad = e.target.value as SimulatorVadMode
                  setSimulatorConfig((current) =>
                    withInteractionMode(
                      current,
                      vad === 'automatic' ? 'naturalistic' : 'controlled',
                    ),
                  )
                }}
              >
                <option value="explicit">Explicit activity boundaries</option>
                <option value="automatic">Automatic VAD</option>
              </select>
            </label>
          </div>
          <div className="field">
            <span>Scenario control</span>
            <div className="small">
              <code>{simulatorConfig.state_driver}</code> · persistent session
              {simulatorConfig.backend === 'gemini_live_native'
                ? ' (fixed for the ordinary experimental lane)'
                : ' (legacy control configuration)'}
            </div>
          </div>
          {simulatorConfig.backend === 'gemini_live_native' &&
            simulatorConfig.interaction_mode === 'naturalistic' && (
              <fieldset style={{ border: 0, padding: 0, margin: 0 }}>
                <legend className="small">Unqualified natural-conversation preview</legend>
                <div className="checklist">
                  <label>
                    <input
                      type="checkbox"
                      checked={simulatorConfig.affective_dialog}
                      onChange={(e) =>
                        setSimulatorConfig((current) => ({
                          ...current,
                          affective_dialog: e.target.checked,
                          feature_flags: {
                            ...current.feature_flags,
                            affective_dialog_enabled: e.target.checked,
                          },
                        }))
                      }
                    />
                    Affective dialog <span className="muted">· experimental</span>
                  </label>
                  <label>
                    <input
                      type="checkbox"
                      checked={simulatorConfig.proactive_audio}
                      onChange={(e) =>
                        setSimulatorConfig((current) => ({
                          ...current,
                          proactive_audio: e.target.checked,
                          feature_flags: {
                            ...current.feature_flags,
                            proactive_audio_enabled: e.target.checked,
                          },
                        }))
                      }
                    />
                    Proactive audio <span className="muted">· experimental</span>
                  </label>
                </div>
              </fieldset>
            )}
          {naturalisticUnqualified && (
            <div className="callout" role="status" style={{ borderLeftColor: 'var(--warning)' }}>
              <strong>Automatic-VAD simulator mode is not release-qualified.</strong>
              <div className="small">
                Recent probes did not close reliably. You may save this configuration, but launching
                it is disabled until a bounded Vertex end-to-end trial passes.
              </div>
            </div>
          )}
          <div className="callout" aria-label="Simulator instrument status">
            <strong>
              {simulatorConfig.backend === 'gemini_live_native'
                ? 'Experimental Live-native candidate · zero release authority'
                : 'Gemini TTS · legacy reproducibility control'}
            </strong>
            <div className="small">
              Evidence <code>{simulatorConfig.condition_evidence_mode}</code> · contract{' '}
              <code>{simulatorConfig.evidence_contract_version}</code> · matcher{' '}
              <code>{CONDITION_EVIDENCE_MATCHER_VERSION}</code> (
              {simulatorConfig.condition_evidence_mode === 'harness_evidence'
                ? 'applied'
                : 'not applied'}
              ) · table <code>{CONDITION_EVIDENCE_EQUIVALENCE_TABLE_VERSION}</code>
            </div>
            <div className="small">
              Driver <code>{simulatorConfig.state_driver}</code> · release{' '}
              <code>{simulatorConfig.simulator_release}</code> · transactional prefetch{' '}
              <strong>
                {simulatorConfig.feature_flags.transactional_prefetch_enabled ? 'On' : 'Off'}
              </strong>
            </div>
          </div>
          <p className="small muted" style={{ marginBottom: 0 }}>
            {simulatorConfig.backend === 'gemini_live_native'
              ? '2 persistent Live connections per trial. This same-family model-claim lane is exploratory and cannot support headline comparisons.'
              : '1 Live connection per trial. Retained as the reproducibility control.'}{' '}
            Selected noise, telephony, and barge-in perturbations above are still applied to caller
            audio in both modes.
          </p>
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
          disabled={!matrixValid || naturalisticUnqualified || createRun.isPending}
          onClick={() => launch(true)}
        >
          {simulatorConfig.backend === 'gemini_live_native'
            ? 'Launch experimental run'
            : 'Launch control run'}
        </button>
        {!matrixValid && (
          <span className="small muted">
            Pick at least one config and one scenario to continue.
          </span>
        )}
        {matrixValid && naturalisticUnqualified && (
          <span className="small muted">
            Switch to Controlled mode to launch this experimental Live run.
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
