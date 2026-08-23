/**
 * Client-side mirror of the §15 cost estimator
 * (libs/aggregation/src/eval_aggregation/costmodel.py) so the run designer
 * can live-update the price as the matrix changes. The server estimate that
 * comes back on POST /runs is authoritative; this mirror uses the identical
 * formula and the same placeholder rate card shape.
 */

export const AUDIO_TOKENS_PER_SECOND = 25.0

export interface RateCard {
  live_input_usd_per_1m_tokens: number
  live_output_usd_per_1m_tokens: number
  sim_usd_per_minute: number
  judge_usd_per_trial: number
  system_instruction_tokens: number
  turns_per_minute: number
  agent_speaking_fraction: number
  simulator_system_instruction_tokens: number
  simulator_input_audio_fraction: number
  simulator_speaking_fraction: number
}

/** Placeholder card — mirrors costmodel.DEFAULT_RATES; deployments inject real prices. */
export const DEFAULT_RATES: RateCard = {
  live_input_usd_per_1m_tokens: 3.0,
  live_output_usd_per_1m_tokens: 12.0,
  sim_usd_per_minute: 0.02,
  judge_usd_per_trial: 0.1,
  system_instruction_tokens: 2000,
  turns_per_minute: 4.0,
  agent_speaking_fraction: 0.5,
  simulator_system_instruction_tokens: 2000,
  simulator_input_audio_fraction: 0.5,
  simulator_speaking_fraction: 0.5,
}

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
  simulator_backend: 'gemini_tts' | 'gemini_live_native'
  simulator_billed_input_tokens_per_trial: number
  simulator_output_tokens_per_trial: number
}

/** (billed input tokens, output tokens) per trial under the §15 triangular-context model. */
export function perTrialTokens(avgMinutes: number, rates: RateCard): [number, number] {
  const fresh = AUDIO_TOKENS_PER_SECOND * 60.0 * avgMinutes
  const nTurns = Math.max(1, Math.round(avgMinutes * rates.turns_per_minute))
  const triangular = (nTurns + 1) / 2.0
  const billedInput = fresh * triangular + rates.system_instruction_tokens * nTurns
  const output = fresh * rates.agent_speaking_fraction
  return [billedInput, output]
}

export function perSimulatorLiveTokens(avgMinutes: number, rates: RateCard): [number, number] {
  const fullAudio = AUDIO_TOKENS_PER_SECOND * 60.0 * avgMinutes
  const nTurns = Math.max(1, Math.round(avgMinutes * rates.turns_per_minute))
  const triangular = (nTurns + 1) / 2.0
  const freshInput = fullAudio * rates.simulator_input_audio_fraction
  const billedInput = freshInput * triangular + rates.simulator_system_instruction_tokens * nTurns
  const output = fullAudio * rates.simulator_speaking_fraction
  return [billedInput, output]
}

export interface EstimateArgs {
  nScenarios: number
  kClean: number
  nPerturbations: number
  kPert: number
  avgMinutes: number
  nConfigs: number
  rates?: RateCard
  expectedRerunRate?: number
  simulatorBackend?: 'gemini_tts' | 'gemini_live_native'
}

export function estimateRun({
  nScenarios,
  kClean,
  nPerturbations,
  kPert,
  avgMinutes,
  nConfigs,
  rates = DEFAULT_RATES,
  expectedRerunRate = 0.15,
  simulatorBackend = 'gemini_tts',
}: EstimateArgs): CostEstimate {
  const trials = nConfigs * nScenarios * (kClean + nPerturbations * kPert)
  const expected = trials * (1.0 + expectedRerunRate)

  const [billedInput, output] = perTrialTokens(avgMinutes, rates)
  const livePerTrial =
    (billedInput / 1e6) * rates.live_input_usd_per_1m_tokens +
    (output / 1e6) * rates.live_output_usd_per_1m_tokens
  const liveUsd = expected * livePerTrial
  let simulatorBilledInput = 0
  let simulatorOutput = 0
  let simUsd: number
  if (simulatorBackend === 'gemini_live_native') {
    ;[simulatorBilledInput, simulatorOutput] = perSimulatorLiveTokens(avgMinutes, rates)
    const simulatorLivePerTrial =
      (simulatorBilledInput / 1e6) * rates.live_input_usd_per_1m_tokens +
      (simulatorOutput / 1e6) * rates.live_output_usd_per_1m_tokens
    simUsd = expected * simulatorLivePerTrial
  } else {
    simUsd = expected * avgMinutes * rates.sim_usd_per_minute
  }
  // Judges only score gate-passing trials: planned trials, not reruns.
  const judgeUsd = trials * rates.judge_usd_per_trial

  return {
    trials,
    expected_trials: expected,
    total_minutes: expected * avgMinutes,
    billed_input_tokens_per_trial: billedInput,
    output_tokens_per_trial: output,
    live_usd: liveUsd,
    sim_usd: simUsd,
    judge_usd: judgeUsd,
    total_usd: liveUsd + simUsd + judgeUsd,
    simulator_backend: simulatorBackend,
    simulator_billed_input_tokens_per_trial: simulatorBilledInput,
    simulator_output_tokens_per_trial: simulatorOutput,
  }
}
