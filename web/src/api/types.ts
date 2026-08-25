/**
 * TypeScript mirrors of the API's Pydantic models
 * (services/api/src/api/models.py + libs/schemas/src/eval_schemas/*).
 * Field names match the wire format exactly (aliases included).
 */

// ---- aggregation (§10) -------------------------------------------------------

export interface PassRatesOut {
  'pass@1': number
  'pass@k': number
  'pass^k': number
  reliability_gap: number
  n_scenarios: number
  n_trials: number
  k: number
  ragged: boolean
  ci: Record<string, [number, number]> | null
}

export interface CellResult {
  agent_config_id: string
  condition: string // "clean" or a perturbation id
  eva_a: PassRatesOut | null
  eva_x: PassRatesOut | null
  eva_p?: PassRatesOut | null
  eva_s?: PassRatesOut | null
}

export interface ResultsResponse {
  run_id: string
  thresholds: Record<string, number>
  resamples: number
  seed: number
  cells: CellResult[]
}

export interface DeltaCell {
  mean_delta: number
  p_raw: number
  p_adjusted: number
  significant: boolean
  n_pairs: number
}

/** Delta cell keys are `${configId}:${dim}:${condition}` (api/aggregate.py). */
export interface DeltasResponse {
  run_id: string
  alpha: number
  n_permutations: number
  seed: number | null
  cells: Record<string, DeltaCell>
}

// ---- runs (§15 estimate + lifecycle counters) ---------------------------------

export interface CostEstimate {
  trials: number
  expected_trials: number
  total_minutes: number
  billed_input_tokens_per_trial: number
  output_tokens_per_trial: number
  live_usd: number
  sim_usd: number
  judge_usd: number
  total_usd: number
  simulator_backend: SimulatorBackend
  simulator_billed_input_tokens_per_trial: number
  simulator_output_tokens_per_trial: number
}

export interface RunEstimates {
  trials: number
  cost_usd: number
  wall_clock_minutes: number | null
}

export type SimulatorBackend = 'gemini_tts' | 'gemini_live_native'
export type SimulatorInteractionMode = 'controlled' | 'naturalistic'
export type SimulatorVadMode = 'explicit' | 'automatic'

// CONDITION_EVIDENCE_UI_CONTRACT_START — parsed by the Python drift-lock test.
export const CONDITION_EVIDENCE_CONTRACT_VERSIONS = {
  legacy_unclassified: 'legacy-v1',
  harness_evidence: 'harness-evidence-v1',
  model_claim_experimental: 'model-claim-v1',
} as const
export const CONDITION_EVIDENCE_MATCHER_VERSION = 'deterministic-speech-v1' as const
export const CONDITION_EVIDENCE_EQUIVALENCE_TABLE_VERSION = 'hi-en-core-v1' as const
// CONDITION_EVIDENCE_UI_CONTRACT_END

export type ConditionEvidenceMode = keyof typeof CONDITION_EVIDENCE_CONTRACT_VERSIONS

export const SIMULATOR_LIVE_MODEL = 'gemini-live-2.5-flash-native-audio' as const

export const VERTEX_LIVE_VOICES = [
  'Zephyr',
  'Kore',
  'Orus',
  'Autonoe',
  'Umbriel',
  'Erinome',
  'Laomedeia',
  'Schedar',
  'Achird',
  'Sadachbia',
  'Puck',
  'Fenrir',
  'Aoede',
  'Enceladus',
  'Algieba',
  'Algenib',
  'Achernar',
  'Gacrux',
  'Zubenelgenubi',
  'Sadaltager',
  'Charon',
  'Leda',
  'Callirrhoe',
  'Iapetus',
  'Despina',
  'Rasalgethi',
  'Alnilam',
  'Pulcherrima',
  'Vindemiatrix',
  'Sulafat',
] as const

export type VertexLiveVoice = (typeof VERTEX_LIVE_VOICES)[number]

export interface SimulatorFeatureFlags {
  live_native_enabled: boolean
  affective_dialog_enabled: boolean
  proactive_audio_enabled: boolean
  transactional_prefetch_enabled: boolean
}

/** Immutable measuring-instrument snapshot stored on the Run. */
export interface SimulatorConfig {
  backend: SimulatorBackend
  model: typeof SIMULATOR_LIVE_MODEL
  support_tier: 'official'
  voice: VertexLiveVoice
  language_code: string
  interaction_mode: SimulatorInteractionMode
  vad_mode: SimulatorVadMode
  state_driver: 'function_tool' | 'harness_context'
  condition_evidence_mode: ConditionEvidenceMode
  evidence_contract_version: string
  affective_dialog: boolean
  proactive_audio: boolean
  temperature: number | null
  seed: number | null
  simulator_release: string
  feature_flags: SimulatorFeatureFlags
}

export const DEFAULT_SIMULATOR_CONFIG: SimulatorConfig = {
  backend: 'gemini_tts',
  model: SIMULATOR_LIVE_MODEL,
  support_tier: 'official',
  voice: 'Kore',
  language_code: 'en-US',
  interaction_mode: 'controlled',
  vad_mode: 'explicit',
  state_driver: 'function_tool',
  condition_evidence_mode: 'legacy_unclassified',
  evidence_contract_version: CONDITION_EVIDENCE_CONTRACT_VERSIONS.legacy_unclassified,
  affective_dialog: false,
  proactive_audio: false,
  temperature: null,
  seed: null,
  simulator_release: 'legacy-tts-v1',
  feature_flags: {
    live_native_enabled: false,
    affective_dialog_enabled: false,
    proactive_audio_enabled: false,
    transactional_prefetch_enabled: false,
  },
}

export interface Run {
  run_id: string
  agent_config_ids: string[]
  scenario_set: string[]
  perturbations: string[]
  k_clean: number
  k_perturbed: number
  thresholds: Record<string, number>
  estimates: RunEstimates
  simulator_config: SimulatorConfig
  simulator_config_hash?: string | null
  metadata: Record<string, unknown>
}

export interface RunCreatedResponse {
  run_id: string
  trials_planned: number
  launched: boolean
  estimate: CostEstimate
}

export interface RunSummary {
  run_id: string
  created_at: string
  states: Record<string, number>
  trials: number
  rerun_rate: number
  failed_infra: number
}

export interface RunDetail extends RunSummary {
  payload: Run
  aggregates: CellResult[] | null
}

// ---- trials (drill-down) ------------------------------------------------------

export type TrialState =
  'queued' | 'running' | 'completed' | 'validating' | 'scored' | 'failed_infra'

export interface TrialDetail {
  trial_id: string
  run_id: string
  scenario_id: string
  agent_config_id: string
  perturbation_id: string | null
  condition: string
  trial_index: number
  state: string
  rerun_count: number
  end_reason: string | null
  resumed: boolean
  artifacts: Record<string, string> | null
  usage: Record<string, unknown> | null
  gate: Record<string, unknown> | null
  scores: Record<string, unknown> | null
  updated_at: string
}

export interface ArtifactLinksResponse {
  trial_id: string
  links: Record<string, string>
  signing: 'none-local' | 'fake-gcs' | 'gcs-v4'
}

// ---- scenarios (§14 studio) ---------------------------------------------------

export type IntentType = 'single' | 'multi' | 'adversarial'
export type ReviewStatus = 'pending' | 'approved' | 'rejected' | 'needs_edit'

export interface EntitySpec {
  type: string
  value: string
  spoken_style?: string | null
}

export interface DecisionNode {
  node_id: string
  condition: string
  action: string
  children: DecisionNode[]
}

export interface ExpectedToolCall {
  name: string
  arguments: Record<string, unknown>
  order?: number | null
  required: boolean
}

export interface StressTestResult {
  model: string
  passed: boolean
  transcript_uri?: string | null
  notes?: string | null
}

export interface ScenarioReview {
  status: ReviewStatus
  reviewer?: string | null
  reviewed_at?: string | null
  stress_test?: StressTestResult | null
  comments?: string | null
}

export interface Scenario {
  scenario_id: string
  domain: string
  intent_type: IntentType
  user_goal: string
  decision_tree: DecisionNode[]
  persona_id: string
  entities: EntitySpec[]
  initial_db: Record<string, unknown>
  ground_truth_db: Record<string, unknown>
  expected_tool_calls: ExpectedToolCall[]
  auth_requirements: Record<string, unknown>
  review: ScenarioReview
}

export interface ScenarioEnvelope {
  scenario: Scenario
  status: string
  updated_at: string
}

export interface ReviewRequest {
  action: 'approve' | 'discard'
  reviewer: string
  comments?: string | null
}

// ---- health & monitor WS ------------------------------------------------------

export interface HealthResponse {
  status: string
  run: Record<string, unknown> | null
}

/** WS /monitor/{run_id} wire protocol (api/routers/monitor.py). */
export type MonitorMessage =
  | { type: 'snapshot'; run_id: string; states: Record<string, string> }
  | { type: 'state'; trial_id: string; state: string; previous: string | null }
  | { type: 'heartbeat'; run_id: string; trials: number }

// ---- onboarding input contract (§4.3) ------------------------------------------

export interface ToolDef {
  name: string
  description: string
  parameters: Record<string, unknown>
}

export interface VadSettings {
  start_sensitivity: 'LOW' | 'MEDIUM' | 'HIGH'
  end_sensitivity: 'LOW' | 'MEDIUM' | 'HIGH'
}

/** The evaluated model is fixed. Simulator selection is a separate Run field. */
export type LiveModelId = 'gemini-live-2.5-flash-native-audio'

export const DEFAULT_LIVE_MODEL: LiveModelId = 'gemini-live-2.5-flash-native-audio'

export const LIVE_MODEL_IDS: LiveModelId[] = ['gemini-live-2.5-flash-native-audio']

export interface AgentConfig {
  config_id: string
  system_instruction: string
  voice: string
  language: string
  /** Live model to use for this config arm. Default: gemini-live-2.5-flash-native-audio. */
  model?: LiveModelId
  tools: ToolDef[]
}

export interface AgentConfigEnvelope {
  config: AgentConfig
  updated_at: string
}

export interface EntityTypeDef {
  name: string
  pattern?: string | null
  spoken_style?: string | null
}

export interface UseCaseSpec {
  name: string
  overview: string
  resolution_definition?: string | null
  policies: string[]
  entity_types: EntityTypeDef[]
}

export interface InputContract {
  use_case: UseCaseSpec
  agent_configs: AgentConfig[]
}

// ---- scenario generation kickoff (§14 wizard → Cloud Run Job) -------------------

export interface GenerateScenariosRequest {
  contract: InputContract
  n_single: number
  n_multi: number
  n_adversarial: number
}

export interface GenerationKickoffResponse {
  job_id: string
  /** false in local/dev mode: no Cloud Run Job configured, row stays pending. */
  triggered: boolean
}

export type GenerationJobState = 'pending' | 'running' | 'done' | 'failed'

/** One scenario slot that was discarded during pool generation. */
export interface DiscardReason {
  scenario_id: string
  reason: string
}

/** PoolReport.counts (scenario_gen.models.StageCounts) plus job-level extras. */
export interface GenerationCounts {
  generated: number
  passed_consistency: number
  discarded: number
  stress_passed: number
  /** Number of scenarios that were inserted into the DB. */
  inserted?: number
  skipped_existing?: number
  /** Total expected (n_single + n_multi + n_adversarial). */
  expected?: number
  /** Present when the pool is non-empty but smaller than expected. */
  discard_reasons?: DiscardReason[]
}

export interface GenerationJobStatus {
  job_id: string
  status: GenerationJobState
  counts: GenerationCounts | null
  error: string | null
  created_at: string
}
