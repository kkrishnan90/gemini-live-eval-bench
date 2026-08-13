import { useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, generateScenarios, getGenerationJob } from '../api/client'
import { useGenerationJobs } from '../api/hooks'
import type {
  AgentConfig,
  EntityTypeDef,
  GenerationCounts,
  GenerationJobState,
  InputContract,
  LiveModelId,
  ToolDef,
} from '../api/types'
import { DEFAULT_LIVE_MODEL, LIVE_MODEL_IDS } from '../api/types'
import { lintToolNames, type LintFinding } from '../lib/lint'
import {
  ZOMATO_RECOMMENDED_COUNTS,
  ZOMATO_RIDER_SAMPLE,
  ZOMATO_SAMPLE_LABEL,
  ZOMATO_THRESHOLD_OVERRIDES,
} from '../samples/zomatoRiderSample'
import {
  INSURANCE_RECOMMENDED_COUNTS,
  INSURANCE_SAMPLE_LABEL,
  INSURANCE_SUPPORT_SAMPLE,
  INSURANCE_THRESHOLD_OVERRIDES,
} from '../samples/insuranceSupportSample'

/** §10 EVA-Bench calibrated defaults (eval_schemas.DEFAULT_THRESHOLDS). */
export const DEFAULT_THRESHOLDS: Record<string, number> = {
  task_completion: 1.0,
  faithfulness: 0.5,
  speech_fidelity: 0.95,
  turn_taking: 0.8,
  progression: 0.5,
  conciseness: 0.5,
  tonality: 0.7,
  fcsr: 0.9,
  instruction_following: 0.85,
  adversarial_robustness: 0.9,
  context_retention: 0.8,
}

export interface WizardState {
  name: string
  overview: string
  resolutionDefinition: string
  policies: string
  configs: { config_id: string; system_instruction: string; voice: string; language: string; model: LiveModelId }[]
  tools: { name: string; description: string; parametersJson: string }[]
  entityTypes: EntityTypeDef[]
  thresholds: Record<string, number>
}

export const STEP_IDS = [
  'use-case',
  'configs',
  'tools',
  'entities',
  'thresholds',
  'contract',
] as const
export type StepId = (typeof STEP_IDS)[number]

export const STEP_LABELS: Record<StepId, string> = {
  'use-case': 'Use case',
  configs: 'System instructions',
  tools: 'Tools',
  entities: 'Entity types',
  thresholds: 'Thresholds',
  contract: 'Contract',
}

const initialState: WizardState = {
  name: '',
  overview: '',
  resolutionDefinition: '',
  policies: '',
  configs: [{ config_id: 'baseline-v1', system_instruction: '', voice: 'Kore', language: 'en-US', model: DEFAULT_LIVE_MODEL }],
  tools: [
    { name: '', description: '', parametersJson: '{\n  "type": "object",\n  "properties": {}\n}' },
  ],
  entityTypes: [
    { name: 'confirmation_code', pattern: '[A-Z0-9]{6}', spoken_style: 'character-by-character' },
  ],
  thresholds: { ...DEFAULT_THRESHOLDS },
}

/** Maps a sample §4.3 contract onto the wizard's state shape; exported for tests. */
export function sampleWizardState(): WizardState {
  const { use_case, agent_configs } = ZOMATO_RIDER_SAMPLE
  return {
    name: use_case.name,
    overview: use_case.overview,
    resolutionDefinition: use_case.resolution_definition ?? '',
    policies: use_case.policies.join('\n'),
    configs: agent_configs.map((c) => ({
      config_id: c.config_id,
      system_instruction: c.system_instruction,
      voice: c.voice,
      language: c.language,
      model: c.model ?? DEFAULT_LIVE_MODEL,
    })),
    tools: (agent_configs[0]?.tools ?? []).map((t) => ({
      name: t.name,
      description: t.description,
      parametersJson: JSON.stringify(t.parameters, null, 2),
    })),
    entityTypes: use_case.entity_types.map((e) => ({ ...e })),
    thresholds: { ...DEFAULT_THRESHOLDS, ...ZOMATO_THRESHOLD_OVERRIDES },
  }
}

export function sampleInsuranceWizardState(): WizardState {
  const { use_case, agent_configs } = INSURANCE_SUPPORT_SAMPLE
  return {
    name: use_case.name,
    overview: use_case.overview,
    resolutionDefinition: use_case.resolution_definition ?? '',
    policies: use_case.policies.join('\n'),
    configs: agent_configs.map((c) => ({
      config_id: c.config_id,
      system_instruction: c.system_instruction,
      voice: c.voice,
      language: c.language,
      model: c.model ?? DEFAULT_LIVE_MODEL,
    })),
    tools: (agent_configs[0]?.tools ?? []).map((t) => ({
      name: t.name,
      description: t.description,
      parametersJson: JSON.stringify(t.parameters, null, 2),
    })),
    entityTypes: use_case.entity_types.map((e) => ({ ...e })),
    thresholds: { ...DEFAULT_THRESHOLDS, ...INSURANCE_THRESHOLD_OVERRIDES },
  }
}

/** Per-step validation; exported for tests. */
export function validateStep(step: StepId, s: WizardState): string[] {
  const errors: string[] = []
  switch (step) {
    case 'use-case':
      if (!s.name.trim()) errors.push('Use case name is required.')
      if (s.overview.trim().length < 40)
        errors.push(
          'Overview is the scenario-generation seed — give it at least a paragraph (40+ characters).',
        )
      break
    case 'configs':
      if (s.configs.length === 0) errors.push('At least one agent config is required.')
      s.configs.forEach((c, i) => {
        if (!c.config_id.trim()) errors.push(`Config ${i + 1}: config_id is required.`)
        if (!c.system_instruction.trim())
          errors.push(
            `Config ${i + 1} (${c.config_id || 'unnamed'}): system instruction is required.`,
          )
      })
      {
        const ids = s.configs.map((c) => c.config_id.trim())
        if (new Set(ids).size !== ids.length) errors.push('config_id values must be unique.')
      }
      break
    case 'tools':
      s.tools.forEach((t, i) => {
        if (!t.name.trim()) errors.push(`Tool ${i + 1}: name is required.`)
        else if (!/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t.name.trim()))
          errors.push(
            `Tool ${i + 1} ('${t.name}'): names must be identifier-like (letters, digits, underscores).`,
          )
        if (!t.description.trim())
          errors.push(`Tool ${i + 1} (${t.name || 'unnamed'}): description is required.`)
        try {
          const parsed: unknown = JSON.parse(t.parametersJson)
          if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed))
            errors.push(
              `Tool ${i + 1} (${t.name || 'unnamed'}): parameters must be a JSON object schema.`,
            )
        } catch {
          errors.push(`Tool ${i + 1} (${t.name || 'unnamed'}): parameters is not valid JSON.`)
        }
      })
      break
    case 'entities':
      s.entityTypes.forEach((e, i) => {
        if (!e.name.trim()) errors.push(`Entity type ${i + 1}: name is required.`)
        if (e.pattern) {
          try {
            new RegExp(e.pattern)
          } catch {
            errors.push(
              `Entity type ${i + 1} (${e.name || 'unnamed'}): pattern is not a valid regex.`,
            )
          }
        }
      })
      break
    case 'thresholds':
      for (const [metric, v] of Object.entries(s.thresholds)) {
        if (!(v >= 0 && v <= 1)) errors.push(`Threshold for ${metric} must be between 0 and 1.`)
      }
      break
    case 'contract':
      break
  }
  return errors
}

/** The §4.3 input contract the wizard produces; exported for tests. */
export function buildContract(s: WizardState): InputContract {
  const tools: ToolDef[] = s.tools
    .filter((t) => t.name.trim())
    .map((t) => {
      let parameters: Record<string, unknown> = {}
      try {
        parameters = JSON.parse(t.parametersJson) as Record<string, unknown>
      } catch {
        /* validated upstream */
      }
      return { name: t.name.trim(), description: t.description.trim(), parameters }
    })
  const agent_configs: AgentConfig[] = s.configs.map((c) => ({
    config_id: c.config_id.trim(),
    system_instruction: c.system_instruction,
    voice: c.voice,
    language: c.language,
    model: c.model,
    tools,
  }))
  return {
    use_case: {
      name: s.name.trim(),
      overview: s.overview.trim(),
      resolution_definition: s.resolutionDefinition.trim() || null,
      policies: s.policies
        .split('\n')
        .map((p) => p.trim())
        .filter(Boolean),
      entity_types: s.entityTypes.filter((e) => e.name.trim()),
    },
    agent_configs,
  }
}

export function LintPanel({ findings }: { findings: LintFinding[] }) {
  return (
    <section aria-label="Tool-name lint" className="stack" style={{ gap: 8 }}>
      <p className="eyebrow" style={{ margin: 0 }}>
        Tool-name lint
      </p>
      <p className="small muted" style={{ margin: 0 }}>
        Advisory, instant feedback — the authoritative lint runs server-side at scenario generation
        (§4.3).
      </p>
      {findings.length === 0 ? (
        <p className="small" style={{ margin: 0 }}>
          No findings. Tool names look abstraction-safe.
        </p>
      ) : (
        findings.map((f, i) => (
          <div key={`${f.tool_name}-${f.code}-${i}`} className={`lint-finding ${f.severity}`}>
            <strong className="mono">{f.tool_name}</strong> · {f.severity.toUpperCase()} ·{' '}
            {f.message}
            {f.suggestion && (
              <div className="small muted">
                Suggested variant: <code className="mono">{f.suggestion}</code>
              </div>
            )}
          </div>
        ))
      )}
    </section>
  )
}

/** Generation kickoff state machine for the final wizard step. */
export type GenPhase =
  | { phase: 'idle' }
  | { phase: 'starting' }
  | {
      phase: 'tracking'
      jobId: string
      triggered: boolean
      status: GenerationJobState
      counts: GenerationCounts | null
      error: string | null
    }
  | { phase: 'error'; message: string }

export function OnboardingWizard({ pollIntervalMs = 3000 }: { pollIntervalMs?: number } = {}) {
  const [state, setState] = useState<WizardState>(initialState)
  const [stepIndex, setStepIndex] = useState(0)
  const [attempted, setAttempted] = useState(false)
  const [nSingle, setNSingle] = useState(3)
  const [nMulti, setNMulti] = useState(0)
  const [nAdversarial, setNAdversarial] = useState(0)
  const [gen, setGen] = useState<GenPhase>({ phase: 'idle' })
  const [sampleLoaded, setSampleLoaded] = useState(false)
  const step = STEP_IDS[stepIndex] ?? 'use-case'

  const errors = validateStep(step, state)
  const findings = useMemo(
    () => lintToolNames(state.tools.filter((t) => t.name.trim())),
    [state.tools],
  )
  const contract = useMemo(() => buildContract(state), [state])
  const contractJson = useMemo(() => JSON.stringify(contract, null, 2), [contract])

  const patch = (p: Partial<WizardState>) => setState((s) => ({ ...s, ...p }))

  const next = () => {
    setAttempted(true)
    if (errors.length === 0) {
      setStepIndex((i) => Math.min(i + 1, STEP_IDS.length - 1))
      setAttempted(false)
    }
  }

  const loadSample = () => {
    const dirty =
      JSON.stringify(state) !== JSON.stringify(initialState) ||
      nSingle !== 3 ||
      nMulti !== 0 ||
      nAdversarial !== 0
    if (
      dirty &&
      !window.confirm(
        'Loading the sample replaces everything you have entered across all wizard steps. Continue?',
      )
    )
      return
    setState(sampleWizardState())
    setNSingle(ZOMATO_RECOMMENDED_COUNTS.n_single)
    setNMulti(ZOMATO_RECOMMENDED_COUNTS.n_multi)
    setNAdversarial(ZOMATO_RECOMMENDED_COUNTS.n_adversarial)
    setAttempted(false)
    setSampleLoaded(true)
  }

  const loadInsuranceSample = () => {
    const dirty =
      JSON.stringify(state) !== JSON.stringify(initialState) ||
      nSingle !== 3 ||
      nMulti !== 0 ||
      nAdversarial !== 0
    if (
      dirty &&
      !window.confirm(
        'Loading the sample replaces everything you have entered across all wizard steps. Continue?',
      )
    )
      return
    setState(sampleInsuranceWizardState())
    setNSingle(INSURANCE_RECOMMENDED_COUNTS.n_single)
    setNMulti(INSURANCE_RECOMMENDED_COUNTS.n_multi)
    setNAdversarial(INSURANCE_RECOMMENDED_COUNTS.n_adversarial)
    setAttempted(false)
    setSampleLoaded(true)
  }

  const startGeneration = async () => {
    setGen({ phase: 'starting' })
    try {
      const res = await generateScenarios({
        contract,
        n_single: nSingle,
        n_multi: nMulti,
        n_adversarial: nAdversarial,
      })
      setGen({
        phase: 'tracking',
        jobId: res.job_id,
        triggered: res.triggered,
        status: res.triggered ? 'running' : 'pending',
        counts: null,
        error: null,
      })
    } catch (e) {
      const message = e instanceof ApiError ? e.detail : String(e)
      setGen({ phase: 'error', message })
    }
  }

  // Recovery: on mount, if the server list has a pending/running job and no
  // local kickoff has happened, restore the tracking card so the user isn't
  // left staring at nothing after navigating away and back.
  const serverJobs = useGenerationJobs()
  const recoveredRef = useRef(false)
  useEffect(() => {
    if (recoveredRef.current || !serverJobs.data || gen.phase !== 'idle') return
    const active = serverJobs.data.find(
      (j) => j.status === 'pending' || j.status === 'running',
    )
    // Once we've decided (with or without an active job), don't attempt again.
    recoveredRef.current = true
    if (active) {
      setGen({
        phase: 'tracking',
        jobId: active.job_id,
        triggered: active.status === 'running',
        status: active.status,
        counts: active.counts,
        error: active.error,
      })
    }
  }, [serverJobs.data, gen.phase])

  const trackingJobId = gen.phase === 'tracking' ? gen.jobId : null
  const trackingStatus = gen.phase === 'tracking' ? gen.status : null
  useEffect(() => {
    if (!trackingJobId || trackingStatus === 'done' || trackingStatus === 'failed') return
    const timer = setInterval(() => {
      getGenerationJob(trackingJobId)
        .then((s) =>
          setGen((g) =>
            g.phase === 'tracking'
              ? { ...g, status: s.status, counts: s.counts, error: s.error }
              : g,
          ),
        )
        .catch(() => {
          /* transient poll failure — keep polling */
        })
    }, pollIntervalMs)
    return () => clearInterval(timer)
  }, [trackingJobId, trackingStatus, pollIntervalMs])

  const download = () => {
    const blob = new Blob([contractJson], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'input-contract.json'
    a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Step 1 of the bench flow</p>
        <h1 className="page-title">Onboarding wizard</h1>
        <p className="page-lede">
          Bring what your team already has — the use case, the exact system instruction(s), and the
          tool definitions. The bench generates everything else: scenarios, personas, mock
          databases, ground truth, judges.
        </p>
      </header>

      <div className="wizard-steps" role="tablist" aria-label="Wizard steps">
        {STEP_IDS.map((id, i) => (
          <button
            key={id}
            type="button"
            aria-current={i === stepIndex ? 'step' : undefined}
            className={i < stepIndex ? 'done' : undefined}
            onClick={() => setStepIndex(i)}
          >
            {i + 1} · {STEP_LABELS[id]}
          </button>
        ))}
      </div>

      {attempted && errors.length > 0 && (
        <div role="alert" className="card" style={{ borderColor: 'var(--critical)' }}>
          {errors.map((e) => (
            <div key={e} className="small field-error">
              {e}
            </div>
          ))}
        </div>
      )}

      <div className="card">
        {step === 'use-case' && (
          <>
            <div className="row" style={{ alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
              <button type="button" className="btn" onClick={loadSample}>
                {ZOMATO_SAMPLE_LABEL}
              </button>
              <button type="button" className="btn" onClick={loadInsuranceSample}>
                {INSURANCE_SAMPLE_LABEL}
              </button>
              {sampleLoaded ? (
                <p role="status" className="small muted" style={{ margin: 0 }}>
                  Sample loaded — review each step
                </p>
              ) : (
                <p className="small muted" style={{ margin: 0 }}>
                  Or start from a complete, ready-to-run example.
                </p>
              )}
            </div>
            <label className="field">
              <span>Use case name</span>
              <input
                type="text"
                value={state.name}
                placeholder="Zomato rider support"
                onChange={(e) => patch({ name: e.target.value })}
              />
            </label>
            <label className="field">
              <span>Overview (½–2 pages: who calls, what the assistant does, key policies)</span>
              <textarea
                rows={8}
                value={state.overview}
                onChange={(e) => patch({ overview: e.target.value })}
              />
            </label>
            <label className="field">
              <span>Resolution definition — what does "done" mean?</span>
              <textarea
                rows={2}
                value={state.resolutionDefinition}
                onChange={(e) => patch({ resolutionDefinition: e.target.value })}
              />
            </label>
            <label className="field">
              <span>Policies and refusal boundaries (one per line)</span>
              <textarea
                rows={4}
                value={state.policies}
                placeholder={'No compensation to ineligible callers'}
                onChange={(e) => patch({ policies: e.target.value })}
              />
            </label>
          </>
        )}

        {step === 'configs' && (
          <div className="stack">
            <p className="small muted" style={{ margin: 0 }}>
              Each config is an A/B arm: the same scenarios run against every config. Add a second
              variant to compare prompt-chained vs monolithic instructions.
            </p>
            {state.configs.map((c, i) => (
              <fieldset key={i} className="card" style={{ border: '1px solid var(--grid)' }}>
                <div className="row">
                  <label className="field grow">
                    <span>config_id</span>
                    <input
                      type="text"
                      value={c.config_id}
                      onChange={(e) => {
                        const configs = state.configs.map((x, j) =>
                          j === i ? { ...x, config_id: e.target.value } : x,
                        )
                        patch({ configs })
                      }}
                    />
                  </label>
                  <label className="field">
                    <span>Voice</span>
                    <input
                      type="text"
                      value={c.voice}
                      onChange={(e) => {
                        const configs = state.configs.map((x, j) =>
                          j === i ? { ...x, voice: e.target.value } : x,
                        )
                        patch({ configs })
                      }}
                    />
                  </label>
                  <label className="field">
                    <span>Language</span>
                    <input
                      type="text"
                      value={c.language}
                      onChange={(e) => {
                        const configs = state.configs.map((x, j) =>
                          j === i ? { ...x, language: e.target.value } : x,
                        )
                        patch({ configs })
                      }}
                    />
                  </label>
                  <label className="field">
                    <span>Live model</span>
                    <select
                      aria-label={`Live model for config ${i + 1}`}
                      value={c.model}
                      onChange={(e) => {
                        const configs = state.configs.map((x, j) =>
                          j === i ? { ...x, model: e.target.value as LiveModelId } : x,
                        )
                        patch({ configs })
                      }}
                    >
                      {LIVE_MODEL_IDS.map((id) => (
                        <option key={id} value={id}>
                          {id}
                        </option>
                      ))}
                    </select>
                  </label>
                  {state.configs.length > 1 && (
                    <button
                      type="button"
                      className="btn danger"
                      onClick={() => patch({ configs: state.configs.filter((_, j) => j !== i) })}
                    >
                      Remove
                    </button>
                  )}
                </div>
                <label className="field" style={{ marginBottom: 0 }}>
                  <span>System instruction (sent verbatim to the Live session)</span>
                  <textarea
                    rows={6}
                    className="code"
                    value={c.system_instruction}
                    onChange={(e) => {
                      const configs = state.configs.map((x, j) =>
                        j === i ? { ...x, system_instruction: e.target.value } : x,
                      )
                      patch({ configs })
                    }}
                  />
                </label>
              </fieldset>
            ))}
            <div>
              <button
                type="button"
                className="btn"
                onClick={() =>
                  patch({
                    configs: [
                      ...state.configs,
                      {
                        config_id: `variant-${state.configs.length + 1}`,
                        system_instruction: '',
                        voice: 'Kore',
                        language: 'en-US',
                        model: DEFAULT_LIVE_MODEL,
                      },
                    ],
                  })
                }
              >
                Add config variant
              </button>
            </div>
          </div>
        )}

        {step === 'tools' && (
          <div className="two-col">
            <div className="stack">
              {state.tools.map((t, i) => (
                <fieldset key={i} className="card" style={{ border: '1px solid var(--grid)' }}>
                  <div className="row">
                    <label className="field grow">
                      <span>Tool name</span>
                      <input
                        type="text"
                        className="mono"
                        value={t.name}
                        placeholder="request_helper_rider"
                        onChange={(e) => {
                          const tools = state.tools.map((x, j) =>
                            j === i ? { ...x, name: e.target.value } : x,
                          )
                          patch({ tools })
                        }}
                      />
                    </label>
                    {state.tools.length > 1 && (
                      <button
                        type="button"
                        className="btn danger"
                        onClick={() => patch({ tools: state.tools.filter((_, j) => j !== i) })}
                      >
                        Remove
                      </button>
                    )}
                  </div>
                  <label className="field">
                    <span>Description (when should the model call it?)</span>
                    <textarea
                      rows={2}
                      value={t.description}
                      onChange={(e) => {
                        const tools = state.tools.map((x, j) =>
                          j === i ? { ...x, description: e.target.value } : x,
                        )
                        patch({ tools })
                      }}
                    />
                  </label>
                  <label className="field" style={{ marginBottom: 0 }}>
                    <span>
                      Parameters (JSON schema; the generator can draft one from the description)
                    </span>
                    <textarea
                      rows={6}
                      className="code"
                      value={t.parametersJson}
                      onChange={(e) => {
                        const tools = state.tools.map((x, j) =>
                          j === i ? { ...x, parametersJson: e.target.value } : x,
                        )
                        patch({ tools })
                      }}
                    />
                  </label>
                </fieldset>
              ))}
              <div>
                <button
                  type="button"
                  className="btn"
                  onClick={() =>
                    patch({
                      tools: [
                        ...state.tools,
                        {
                          name: '',
                          description: '',
                          parametersJson: '{\n  "type": "object",\n  "properties": {}\n}',
                        },
                      ],
                    })
                  }
                >
                  Add tool
                </button>
              </div>
            </div>
            <div className="card" style={{ position: 'sticky', top: 16 }}>
              <LintPanel findings={findings} />
            </div>
          </div>
        )}

        {step === 'entities' && (
          <div className="stack">
            <p className="small muted" style={{ margin: 0 }}>
              Entities the agent must speak aloud correctly — alphanumeric codes are the dominant
              speech-fidelity failure mode. Leave empty to let the generator infer them from tool
              schemas.
            </p>
            {state.entityTypes.map((e, i) => (
              <div key={i} className="row">
                <label className="field grow">
                  <span>Name</span>
                  <input
                    type="text"
                    className="mono"
                    value={e.name}
                    onChange={(ev) => {
                      const entityTypes = state.entityTypes.map((x, j) =>
                        j === i ? { ...x, name: ev.target.value } : x,
                      )
                      patch({ entityTypes })
                    }}
                  />
                </label>
                <label className="field grow">
                  <span>Pattern (regex)</span>
                  <input
                    type="text"
                    className="mono"
                    value={e.pattern ?? ''}
                    onChange={(ev) => {
                      const entityTypes = state.entityTypes.map((x, j) =>
                        j === i ? { ...x, pattern: ev.target.value } : x,
                      )
                      patch({ entityTypes })
                    }}
                  />
                </label>
                <label className="field grow">
                  <span>Spoken style</span>
                  <input
                    type="text"
                    value={e.spoken_style ?? ''}
                    placeholder="character-by-character"
                    onChange={(ev) => {
                      const entityTypes = state.entityTypes.map((x, j) =>
                        j === i ? { ...x, spoken_style: ev.target.value } : x,
                      )
                      patch({ entityTypes })
                    }}
                  />
                </label>
                <button
                  type="button"
                  className="btn danger"
                  onClick={() =>
                    patch({ entityTypes: state.entityTypes.filter((_, j) => j !== i) })
                  }
                >
                  Remove
                </button>
              </div>
            ))}
            <div>
              <button
                type="button"
                className="btn"
                onClick={() =>
                  patch({
                    entityTypes: [
                      ...state.entityTypes,
                      { name: '', pattern: '', spoken_style: '' },
                    ],
                  })
                }
              >
                Add entity type
              </button>
            </div>
          </div>
        )}

        {step === 'thresholds' && (
          <div className="stack">
            <p className="small muted" style={{ margin: 0 }}>
              EVA-Bench calibrated defaults (§10). A conversation passes a dimension only if every
              metric clears its threshold; changed thresholds recompute from stored raw scores.
            </p>
            <table className="data" style={{ maxWidth: 480 }}>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Default</th>
                  <th>Threshold τ</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(state.thresholds).map(([metric, v]) => (
                  <tr key={metric}>
                    <td className="mono">{metric}</td>
                    <td className="muted">{DEFAULT_THRESHOLDS[metric]}</td>
                    <td>
                      <input
                        type="number"
                        aria-label={`Threshold for ${metric}`}
                        min={0}
                        max={1}
                        step={0.05}
                        value={v}
                        style={{ width: 90 }}
                        onChange={(e) =>
                          patch({
                            thresholds: { ...state.thresholds, [metric]: Number(e.target.value) },
                          })
                        }
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {step === 'contract' && (
          <div className="stack">
            <p className="small muted" style={{ margin: 0 }}>
              The §4.3 input contract. Download it, or kick off scenario generation.
            </p>
            <pre className="code" aria-label="Input contract JSON" style={{ maxHeight: 420 }}>
              {contractJson}
            </pre>
            <div className="row" style={{ alignItems: 'flex-end' }}>
              <label className="field">
                <span>Single-intent</span>
                <input
                  type="number"
                  aria-label="Single-intent scenarios"
                  min={0}
                  max={50}
                  value={nSingle}
                  style={{ width: 90 }}
                  onChange={(e) => setNSingle(Math.max(0, Number(e.target.value)))}
                />
              </label>
              <label className="field">
                <span>Multi-intent</span>
                <input
                  type="number"
                  aria-label="Multi-intent scenarios"
                  min={0}
                  max={50}
                  value={nMulti}
                  style={{ width: 90 }}
                  onChange={(e) => setNMulti(Math.max(0, Number(e.target.value)))}
                />
              </label>
              <label className="field">
                <span>Adversarial</span>
                <input
                  type="number"
                  aria-label="Adversarial scenarios"
                  min={0}
                  max={50}
                  value={nAdversarial}
                  style={{ width: 90 }}
                  onChange={(e) => setNAdversarial(Math.max(0, Number(e.target.value)))}
                />
              </label>
            </div>
            {nMulti > 0 && nSingle < 2 && (
              <p role="alert" className="small field-error" style={{ margin: 0 }}>
                Multi-intent scenarios are composed from at least 2 single-intent scenarios
                — set single-intent ≥ 2 or multi-intent to 0 (requested single={nSingle}).
              </p>
            )}
            <div className="row">
              <button type="button" className="btn" onClick={download}>
                Download input-contract.json
              </button>
              <button
                type="button"
                className="btn primary"
                disabled={
                  (nMulti > 0 && nSingle < 2) ||
                  gen.phase === 'starting' ||
                  (gen.phase === 'tracking' && gen.status !== 'done' && gen.status !== 'failed')
                }
                onClick={() => void startGeneration()}
              >
                Generate scenarios
              </button>
            </div>
            {gen.phase === 'error' && (
              <div role="alert" className="card" style={{ borderColor: 'var(--critical)' }}>
                <div className="small field-error">Generation kickoff failed: {gen.message}</div>
              </div>
            )}
            {gen.phase === 'tracking' && (
              <div role="status" aria-label="Generation job status" className="card">
                <p className="small" style={{ margin: 0 }}>
                  Generation job <code className="mono">{gen.jobId}</code> —{' '}
                  <strong>{gen.status}</strong>
                </p>
                {!gen.triggered && gen.status === 'pending' && (
                  <p className="small muted" style={{ margin: 0 }}>
                    Dev mode: no Cloud Run job is configured, so nothing was executed. Run{' '}
                    <code className="mono">python -m scenario_gen.job</code> with this contract; the
                    status above updates when the job reports in.
                  </p>
                )}
                {(gen.status === 'pending' || gen.status === 'running') && (
                  <p className="small muted" style={{ margin: 0 }}>
                    Polling every {Math.round(pollIntervalMs / 1000)}s — generation typically takes
                    a few minutes per scenario (joint generation, consistency checks, frontier
                    stress test).
                  </p>
                )}
                {gen.status === 'done' && (
                  <div className="stack" style={{ gap: 8 }}>
                    {gen.counts && (() => {
                      const { inserted, expected, discarded, discard_reasons } = gen.counts
                      const isPartial =
                        discard_reasons && discard_reasons.length > 0
                      const headline = isPartial
                        ? `${inserted ?? gen.counts.passed_consistency} of ${expected ?? '?'} scenarios generated — ${discarded} discarded`
                        : `Generated ${gen.counts.generated} · passed checks ${gen.counts.passed_consistency} · discarded ${discarded} · verified solvable ${gen.counts.stress_passed}`
                      return (
                        <>
                          <p className="small" style={{ margin: 0 }}>{headline}</p>
                          {isPartial && discard_reasons && (
                            <details>
                              <summary className="small muted" style={{ cursor: 'pointer' }}>
                                {discarded} slot{discarded === 1 ? '' : 's'} discarded — see reasons
                              </summary>
                              <ul className="small" style={{ margin: '4px 0 0', paddingLeft: 16 }}>
                                {discard_reasons.map((d) => (
                                  <li key={d.scenario_id} className="muted">
                                    <strong>{d.scenario_id}</strong>: {d.reason}
                                  </li>
                                ))}
                              </ul>
                            </details>
                          )}
                        </>
                      )
                    })()}
                    <div>
                      <a className="btn primary" href="/scenarios">
                        Review in Scenario studio
                      </a>
                    </div>
                  </div>
                )}
                {gen.status === 'failed' && (
                  <p className="small field-error" style={{ margin: 0 }}>
                    Generation failed: {gen.error ?? 'unknown error'}
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="row">
        <button
          type="button"
          className="btn"
          disabled={stepIndex === 0}
          onClick={() => setStepIndex((i) => Math.max(0, i - 1))}
        >
          Back
        </button>
        {stepIndex < STEP_IDS.length - 1 && (
          <button type="button" className="btn primary" onClick={next}>
            Continue
          </button>
        )}
      </div>
    </div>
  )
}
