"""Run cost estimator + reconciliation (spec §15).

Spec formula:  ``trials × (avg_minutes × live_rate + sim_rate + judge_rate)
× (1 + expected_rerun_rate)`` — refined here with the §15 per-turn context
re-billing approximation for the Live API leg.

Live-leg token model (documented approximation):

- Fresh audio input tokens per trial: ``F = 25 tokens/s × 60 × avg_minutes``
  (Live API audio ≈ 25 tokens/sec).
- Each turn is billed for the ENTIRE accumulated context (including the
  system instruction). With ``n`` turns of roughly equal length, turn ``j``
  re-bills ≈ ``j/n × F`` accumulated audio, so total billed audio input is
  the triangular sum ``F × (n + 1) / 2`` — the *triangular context growth
  factor* ``(n_turns + 1) / 2`` — plus ``system_tokens × n_turns`` for the
  instruction re-billed every turn.
- Output audio tokens: the agent speaks roughly half the wall clock →
  ``F × agent_speaking_fraction`` (default 0.5), billed once (output is not
  re-billed as accumulated context in this approximation; it re-enters the
  input context of LATER turns, which the triangular factor already models
  to first order by treating the accumulated context as proportional to
  elapsed conversation time).

Rates default to a placeholder :data:`DEFAULT_RATES` card — real deployments
inject their negotiated/current prices; post-run, :func:`reconcile` compares
the estimate against metered ``usage`` rows so the estimator self-corrects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AUDIO_TOKENS_PER_SECOND",
    "DEFAULT_RATES",
    "CostEstimate",
    "CostReconciliation",
    "RateCard",
    "estimate_run",
    "per_trial_tokens",
    "per_simulator_live_tokens",
    "reconcile",
]

#: Live API audio tokenization rate (spec §15: input ≈ 25 tokens/sec).
AUDIO_TOKENS_PER_SECOND = 25.0


@dataclass(frozen=True)
class RateCard:
    """Unit prices for the three §15 cost centers (USD)."""

    live_input_usd_per_1m_tokens: float
    live_output_usd_per_1m_tokens: float
    sim_usd_per_minute: float  # simulator brain calls + TTS characters
    judge_usd_per_trial: float  # ~8 judge calls per valid trial

    # token-model knobs
    system_instruction_tokens: int = 2_000
    turns_per_minute: float = 4.0
    agent_speaking_fraction: float = 0.5
    simulator_system_instruction_tokens: int = 2_000
    simulator_input_audio_fraction: float = 0.5
    simulator_speaking_fraction: float = 0.5


#: Placeholder card — inject real prices per deployment (see module docstring).
DEFAULT_RATES = RateCard(
    live_input_usd_per_1m_tokens=3.00,
    live_output_usd_per_1m_tokens=12.00,
    sim_usd_per_minute=0.02,
    judge_usd_per_trial=0.10,
)


@dataclass(frozen=True)
class CostEstimate:
    """Pre-launch estimate for the run designer (§14 screen 3)."""

    trials: int  # planned trials (before reruns)
    expected_trials: float  # trials × (1 + expected_rerun_rate)
    total_minutes: float  # expected audio minutes incl. reruns
    billed_input_tokens_per_trial: float
    output_tokens_per_trial: float
    live_usd: float
    sim_usd: float
    judge_usd: float
    total_usd: float
    simulator_backend: str = "gemini_tts"
    simulator_billed_input_tokens_per_trial: float = 0.0
    simulator_output_tokens_per_trial: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "expected_trials": self.expected_trials,
            "total_minutes": self.total_minutes,
            "billed_input_tokens_per_trial": self.billed_input_tokens_per_trial,
            "output_tokens_per_trial": self.output_tokens_per_trial,
            "live_usd": self.live_usd,
            "sim_usd": self.sim_usd,
            "judge_usd": self.judge_usd,
            "total_usd": self.total_usd,
            "simulator_backend": self.simulator_backend,
            "simulator_billed_input_tokens_per_trial": (
                self.simulator_billed_input_tokens_per_trial
            ),
            "simulator_output_tokens_per_trial": self.simulator_output_tokens_per_trial,
        }


def per_trial_tokens(avg_minutes: float, rates: RateCard) -> tuple[float, float]:
    """(billed input tokens, output tokens) per trial under the §15 model."""
    fresh = AUDIO_TOKENS_PER_SECOND * 60.0 * avg_minutes
    n_turns = max(1, round(avg_minutes * rates.turns_per_minute))
    triangular = (n_turns + 1) / 2.0
    billed_input = fresh * triangular + rates.system_instruction_tokens * n_turns
    output = fresh * rates.agent_speaking_fraction
    return billed_input, output


def per_simulator_live_tokens(avg_minutes: float, rates: RateCard) -> tuple[float, float]:
    """Token curve for the second Live session used by the caller.

    The caller session listens to the evaluated agent and emits caller
    speech, so its input/output fractions are explicit and independently
    calibratable from production usage metadata.
    """
    full_audio = AUDIO_TOKENS_PER_SECOND * 60.0 * avg_minutes
    n_turns = max(1, round(avg_minutes * rates.turns_per_minute))
    triangular = (n_turns + 1) / 2.0
    fresh_input = full_audio * rates.simulator_input_audio_fraction
    billed_input = (
        fresh_input * triangular + rates.simulator_system_instruction_tokens * n_turns
    )
    output = full_audio * rates.simulator_speaking_fraction
    return billed_input, output


def estimate_run(
    n_scenarios: int,
    k_clean: int,
    perturbations: Sequence[str] | int,
    k_pert: int,
    avg_minutes: float,
    rates: RateCard = DEFAULT_RATES,
    expected_rerun_rate: float = 0.15,
    *,
    n_configs: int = 1,
    simulator_backend: str = "gemini_tts",
) -> CostEstimate:
    """Price a run before launch (per §15; see module docstring for the model).

    ``perturbations`` may be the perturbation-id list or just a count.
    Trial count: ``n_configs × n_scenarios × (k_clean + n_pert × k_pert)``.
    """
    n_pert = perturbations if isinstance(perturbations, int) else len(perturbations)
    trials = n_configs * n_scenarios * (k_clean + n_pert * k_pert)
    expected = trials * (1.0 + expected_rerun_rate)

    billed_input, output = per_trial_tokens(avg_minutes, rates)
    live_per_trial = (
        billed_input / 1e6 * rates.live_input_usd_per_1m_tokens
        + output / 1e6 * rates.live_output_usd_per_1m_tokens
    )
    live_usd = expected * live_per_trial
    simulator_billed_input = simulator_output = 0.0
    if simulator_backend == "gemini_tts":
        sim_usd = expected * avg_minutes * rates.sim_usd_per_minute
    elif simulator_backend == "gemini_live_native":
        simulator_billed_input, simulator_output = per_simulator_live_tokens(
            avg_minutes, rates
        )
        simulator_live_per_trial = (
            simulator_billed_input / 1e6 * rates.live_input_usd_per_1m_tokens
            + simulator_output / 1e6 * rates.live_output_usd_per_1m_tokens
        )
        sim_usd = expected * simulator_live_per_trial
    else:
        raise ValueError(f"unsupported simulator_backend: {simulator_backend!r}")
    # judges only score gate-passing trials: planned trials, not reruns.
    judge_usd = trials * rates.judge_usd_per_trial

    return CostEstimate(
        trials=trials,
        expected_trials=expected,
        total_minutes=expected * avg_minutes,
        billed_input_tokens_per_trial=billed_input,
        output_tokens_per_trial=output,
        live_usd=live_usd,
        sim_usd=sim_usd,
        judge_usd=judge_usd,
        total_usd=live_usd + sim_usd + judge_usd,
        simulator_backend=simulator_backend,
        simulator_billed_input_tokens_per_trial=simulator_billed_input,
        simulator_output_tokens_per_trial=simulator_output,
    )


@dataclass(frozen=True)
class CostReconciliation:
    """Post-run actuals vs estimate (feeds the self-correcting estimator)."""

    estimated_usd: float
    actual_usd: float
    delta_usd: float
    ratio: float | None  # actual / estimate; None when estimate is 0
    actual_trials: int
    actual_input_tokens: int
    actual_output_tokens: int
    actual_agent_input_tokens: int = 0
    actual_agent_output_tokens: int = 0
    actual_simulator_input_tokens: int = 0
    actual_simulator_output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_usd": self.estimated_usd,
            "actual_usd": self.actual_usd,
            "delta_usd": self.delta_usd,
            "ratio": self.ratio,
            "actual_trials": self.actual_trials,
            "actual_input_tokens": self.actual_input_tokens,
            "actual_output_tokens": self.actual_output_tokens,
            "actual_agent_input_tokens": self.actual_agent_input_tokens,
            "actual_agent_output_tokens": self.actual_agent_output_tokens,
            "actual_simulator_input_tokens": self.actual_simulator_input_tokens,
            "actual_simulator_output_tokens": self.actual_simulator_output_tokens,
        }


def reconcile(
    estimate: CostEstimate,
    actual_usage_rows: Iterable[Mapping[str, Any] | None],
) -> CostReconciliation:
    """Compare an estimate against metered per-trial ``usage`` rows.

    Rows are ``TrialUsage``-shaped mappings (``input_tokens``,
    ``output_tokens``, ``cost_usd``); ``None`` rows (trials without usage
    yet) count toward nothing.
    """
    trials = 0
    in_tokens = out_tokens = 0
    agent_in = agent_out = simulator_in = simulator_out = 0
    actual_usd = 0.0
    for row in actual_usage_rows:
        if row is None:
            continue
        trials += 1
        legs = row.get("legs")
        if isinstance(legs, Mapping):
            agent = legs.get("agent_under_test") or {}
            simulator = legs.get("user_simulator") or {}
            row_agent_in = int(agent.get("input_tokens", 0) or 0)
            row_agent_out = int(agent.get("output_tokens", 0) or 0)
            row_simulator_in = int(simulator.get("input_tokens", 0) or 0)
            row_simulator_out = int(simulator.get("output_tokens", 0) or 0)
            agent_in += row_agent_in
            agent_out += row_agent_out
            simulator_in += row_simulator_in
            simulator_out += row_simulator_out
            in_tokens += row_agent_in + row_simulator_in
            out_tokens += row_agent_out + row_simulator_out
            leg_cost = sum(
                float(leg.get("cost_usd", 0.0) or 0.0)
                for leg in (agent, simulator)
            )
            actual_usd += leg_cost or float(row.get("cost_usd", 0.0) or 0.0)
        else:
            row_input = int(row.get("input_tokens", 0) or 0)
            row_output = int(row.get("output_tokens", 0) or 0)
            in_tokens += row_input
            out_tokens += row_output
            agent_in += row_input
            agent_out += row_output
            actual_usd += float(row.get("cost_usd", 0.0) or 0.0)
    return CostReconciliation(
        estimated_usd=estimate.total_usd,
        actual_usd=actual_usd,
        delta_usd=actual_usd - estimate.total_usd,
        ratio=(actual_usd / estimate.total_usd) if estimate.total_usd else None,
        actual_trials=trials,
        actual_input_tokens=in_tokens,
        actual_output_tokens=out_tokens,
        actual_agent_input_tokens=agent_in,
        actual_agent_output_tokens=agent_out,
        actual_simulator_input_tokens=simulator_in,
        actual_simulator_output_tokens=simulator_out,
    )
