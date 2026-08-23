import { describe, expect, it } from 'vitest'
import { DEFAULT_RATES, estimateRun, perTrialTokens } from './cost'

/**
 * Reference values computed with the authoritative Python implementation
 * (libs/aggregation/src/eval_aggregation/costmodel.py) — the TS mirror must
 * reproduce them exactly.
 */
describe('estimateRun — client mirror of §15 costmodel.estimate_run', () => {
  it('matches Python for 2 configs × 30 scenarios × (k=5 clean + 6 perts × k=3) @ 4 min', () => {
    const e = estimateRun({
      nScenarios: 30,
      kClean: 5,
      nPerturbations: 6,
      kPert: 3,
      avgMinutes: 4,
      nConfigs: 2,
    })
    expect(e.trials).toBe(1380)
    expect(e.expected_trials).toBeCloseTo(1587, 6)
    expect(e.total_minutes).toBeCloseTo(6348, 6)
    expect(e.billed_input_tokens_per_trial).toBeCloseTo(83000, 6)
    expect(e.output_tokens_per_trial).toBeCloseTo(3000, 6)
    expect(e.live_usd).toBeCloseTo(452.295, 6)
    expect(e.sim_usd).toBeCloseTo(126.96, 6)
    expect(e.judge_usd).toBeCloseTo(138.0, 6)
    expect(e.total_usd).toBeCloseTo(717.255, 6)
  })

  it('matches Python for a small single-config run', () => {
    const e = estimateRun({
      nScenarios: 3,
      kClean: 5,
      nPerturbations: 1,
      kPert: 3,
      avgMinutes: 4,
      nConfigs: 1,
    })
    expect(e.trials).toBe(24)
    expect(e.total_usd).toBeCloseTo(12.474, 6)
  })

  it('prices the Live-native caller as a second independently metered Live leg', () => {
    const e = estimateRun({
      nScenarios: 3,
      kClean: 2,
      nPerturbations: 1,
      kPert: 1,
      avgMinutes: 5,
      nConfigs: 1,
      simulatorBackend: 'gemini_live_native',
    })
    expect(e.simulator_backend).toBe('gemini_live_native')
    expect(e.simulator_billed_input_tokens_per_trial).toBeCloseTo(79_375, 6)
    expect(e.simulator_output_tokens_per_trial).toBeCloseTo(3_750, 6)
    expect(e.sim_usd).toBeCloseTo(10.35 * ((79_375 / 1e6) * 3 + (3_750 / 1e6) * 12), 6)
  })

  it('per-trial token model: triangular context growth + per-turn system re-billing', () => {
    const [billedInput, output] = perTrialTokens(4, DEFAULT_RATES)
    // fresh = 25 * 60 * 4 = 6000; n_turns = 16; triangular = 8.5
    // billed = 6000 * 8.5 + 2000 * 16 = 83_000; output = 6000 * 0.5
    expect(billedInput).toBe(6000 * 8.5 + 2000 * 16)
    expect(output).toBe(3000)
  })

  it('zero scenarios prices to zero trials', () => {
    const e = estimateRun({
      nScenarios: 0,
      kClean: 5,
      nPerturbations: 3,
      kPert: 3,
      avgMinutes: 4,
      nConfigs: 2,
    })
    expect(e.trials).toBe(0)
    expect(e.total_usd).toBe(0)
  })
})
