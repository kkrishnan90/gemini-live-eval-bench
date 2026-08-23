"""Unit tests for the NO-VAD turn policy (task 4.3). VirtualClock throughout."""

from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Coroutine
from typing import Any

import pytest
from audiobus.types import VirtualClock
from eval_schemas.scenario import Persona
from trial_worker.simulator import TurnPolicy, TurnTrigger, gap_range_for_persona
from trial_worker.simulator.policy import (
    BACKCHANNEL_TOKENS,
    DEFAULT_GAP_RANGE_MS,
    AgentPlayout,
    BackchannelPolicy,
)


class FakePlayout:
    """Minimal implementation of the policy's AgentPlayout protocol."""

    def __init__(self, playing: bool = False) -> None:
        self.is_playing = playing
        self._end = asyncio.Event()

    def start_speech(self) -> None:
        self.is_playing = True

    def end_speech(self) -> None:
        self.is_playing = False
        self._end.set()

    async def wait_agent_speech_end(self) -> None:
        await self._end.wait()


async def spin(n: int = 5) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def drive(clock: VirtualClock, coro: Coroutine[Any, Any, TurnTrigger], step_ms: float = 10.0):
    """Advance the virtual clock in steps until the coroutine completes.

    Returns (result, elapsed_ms at completion).
    """
    task = asyncio.create_task(coro)
    await spin()
    while not task.done():
        clock.advance(step_ms)
        await spin()
    return task.result(), clock.now_ms()


def test_protocol_conformance() -> None:
    assert isinstance(FakePlayout(), AgentPlayout)


def test_persona_gap_ranges() -> None:
    assert gap_range_for_persona(Persona(persona_id="p", patience="impatient")) == (150, 300)
    assert gap_range_for_persona(Persona(persona_id="p", patience="patient")) == (600, 900)
    assert gap_range_for_persona(Persona(persona_id="p")) == DEFAULT_GAP_RANGE_MS
    assert gap_range_for_persona(None) == (300, 600)

    clock = VirtualClock()
    policy = TurnPolicy(clock, rng_seed=1, persona=Persona(persona_id="p", patience="impatient"))
    assert policy.gap_range_ms == (150, 300)
    # Explicit gap_ms overrides the persona mapping.
    policy2 = TurnPolicy(
        clock, rng_seed=1, persona=Persona(persona_id="p", patience="patient"), gap_ms=(10, 20)
    )
    assert policy2.gap_range_ms == (10, 20)


def test_gaps_within_range_and_seed_deterministic() -> None:
    clock = VirtualClock()
    a = TurnPolicy(
        clock, rng_seed=42, gap_ms=(150, 300), think_pause_prob=0.0, fast_response_prob=0.0
    )
    b = TurnPolicy(
        clock, rng_seed=42, gap_ms=(150, 300), think_pause_prob=0.0, fast_response_prob=0.0
    )
    c = TurnPolicy(
        clock, rng_seed=7, gap_ms=(150, 300), think_pause_prob=0.0, fast_response_prob=0.0
    )

    seq_a = [a.next_gap_ms() for _ in range(20)]
    seq_b = [b.next_gap_ms() for _ in range(20)]
    seq_c = [c.next_gap_ms() for _ in range(20)]

    assert all(150 <= g <= 300 for g in seq_a)
    assert seq_a == seq_b  # same seed -> same gap sequence
    assert seq_a != seq_c  # different seed -> different sequence


# ------------------------------------------------------ D-GAPS distribution


def test_gap_median_within_band_near_geometric_center() -> None:
    """Pure-RNG stats: log-normal median sits inside the band, at its
    geometric center (VirtualClock-independent)."""
    lo, hi = DEFAULT_GAP_RANGE_MS
    policy = TurnPolicy(VirtualClock(), rng_seed=1234, think_pause_prob=0.0, fast_response_prob=0.0)
    draws = sorted(policy.next_gap_ms() for _ in range(4001))
    median = draws[len(draws) // 2]
    assert lo <= median <= hi
    geometric_center = math.sqrt(lo * hi)  # exp(mu)
    assert abs(median - geometric_center) <= 0.05 * geometric_center
    # Clipped: every draw inside the band; tails exist near both edges.
    assert all(lo <= g <= hi for g in draws)


def test_think_and_fast_paths_with_extreme_probs() -> None:
    clock = VirtualClock()
    thinker = TurnPolicy(clock, rng_seed=5, think_pause_prob=1.0, fast_response_prob=0.0)
    gaps = [thinker.next_gap_ms() for _ in range(50)]
    assert all(2000.0 <= g <= 4000.0 for g in gaps)

    sprinter = TurnPolicy(clock, rng_seed=5, think_pause_prob=0.0, fast_response_prob=1.0)
    lo, hi = DEFAULT_GAP_RANGE_MS
    gaps = [sprinter.next_gap_ms() for _ in range(50)]
    assert all(80.0 <= g < float(lo) for g in gaps)  # below band min, 80 ms floor


def test_default_probs_mix_paths_statistically() -> None:
    """Defaults (fast .10 / think .05): ~10% below the band, ~5% long pauses,
    the rest clipped inside it."""
    policy = TurnPolicy(VirtualClock(), rng_seed=99)
    lo, hi = DEFAULT_GAP_RANGE_MS
    n = 4000
    draws = [policy.next_gap_ms() for _ in range(n)]
    fast = sum(g < lo for g in draws) / n
    think = sum(g > hi for g in draws) / n
    assert 0.06 <= fast <= 0.14
    assert 0.02 <= think <= 0.08
    assert all(80.0 <= g and (g <= hi or 2000.0 <= g <= 4000.0) for g in draws)


def test_spontaneous_barge_in_fraction_slot() -> None:
    """maybe_spontaneous_fraction per contract (worker merges with scripted)."""
    clock = VirtualClock()

    off = TurnPolicy(clock, rng_seed=1, spontaneous_barge_in_prob=0.0)
    assert off.effective_spontaneous_prob == 0.0
    assert all(off.maybe_spontaneous_fraction(2000.0) is None for _ in range(100))

    always = TurnPolicy(clock, rng_seed=7, spontaneous_barge_in_prob=1.0)
    # Severity 0 halves the base (F1 formula) and the 0.35 ceiling clamps.
    assert always.effective_spontaneous_prob == pytest.approx(0.35)
    fractions = [always.maybe_spontaneous_fraction(2000.0) for _ in range(400)]
    fired = [f for f in fractions if f is not None]
    rate = len(fired) / len(fractions)
    assert 0.28 <= rate <= 0.42  # effective prob is 0.35 at severity 0
    assert all(0.15 <= f <= 0.6 for f in fired)
    # Deterministic given the seed.
    again = TurnPolicy(clock, rng_seed=7, spontaneous_barge_in_prob=1.0)
    assert [again.maybe_spontaneous_fraction(2000.0) for _ in range(10)] == fractions[:10]

    quarter = TurnPolicy(clock, rng_seed=3, spontaneous_barge_in_prob=0.5)
    assert quarter.effective_spontaneous_prob == pytest.approx(0.25)
    rate = sum(quarter.maybe_spontaneous_fraction(5000.0) is not None for _ in range(1000)) / 1000
    assert 0.18 <= rate <= 0.32
    # No utterance duration -> never fires.
    assert quarter.maybe_spontaneous_fraction(None) is None
    assert quarter.maybe_spontaneous_fraction(0.0) is None


# ------------------------------------------------------- F1 noise severity


@pytest.mark.parametrize(
    ("severity", "expected"),
    [
        (0.0, 0.5),
        (0.2, 1.0),  # 0.5 + 2.5*0.2 = 1.0
        (0.5, 1.75),
        (1.0, 3.0),
    ],
)
def test_effective_spontaneous_formula_scales_linearly(severity: float, expected: float) -> None:
    """effective = clamp(base x (0.5 + 2.5 x severity), 0, 0.35); below the
    ceiling it is exactly linear in severity."""
    base = 0.10
    policy = TurnPolicy(
        VirtualClock(), rng_seed=1, spontaneous_barge_in_prob=base, noise_severity=severity
    )
    assert policy.effective_spontaneous_prob == pytest.approx(min(base * expected, 0.35))


def test_effective_spontaneous_monotonic_in_severity() -> None:
    probs = [
        TurnPolicy(
            VirtualClock(), rng_seed=1, spontaneous_barge_in_prob=0.12, noise_severity=s / 10
        ).effective_spontaneous_prob
        for s in range(11)
    ]
    assert all(b >= a for a, b in zip(probs, probs[1:], strict=False))
    # Clamped to [0, 0.35] everywhere; saturates at the ceiling.
    assert probs[0] == pytest.approx(0.06)
    assert probs[-1] == pytest.approx(0.35)


def test_effective_spontaneous_clamps_and_severity_clamp() -> None:
    """Ceiling 0.35 regardless of base; out-of-range severity inputs clamp."""
    hot = TurnPolicy(VirtualClock(), rng_seed=1, spontaneous_barge_in_prob=0.9, noise_severity=1.0)
    assert hot.effective_spontaneous_prob == 0.35

    over = TurnPolicy(VirtualClock(), rng_seed=1, noise_severity=5.0)
    assert over.noise_severity == 1.0
    under = TurnPolicy(VirtualClock(), rng_seed=1, noise_severity=-2.0)
    assert under.noise_severity == 0.0
    # Negative base stays clamped at zero.
    neg = TurnPolicy(VirtualClock(), rng_seed=1, spontaneous_barge_in_prob=-0.5)
    assert neg.effective_spontaneous_prob == 0.0


def test_noise_severity_widens_think_pause_rate() -> None:
    """Think-pause probability scales x(1 + severity) (D-GAPS x F1)."""
    n = 4000
    hi = DEFAULT_GAP_RANGE_MS[1]

    def think_rate(severity: float) -> float:
        policy = TurnPolicy(VirtualClock(), rng_seed=99, noise_severity=severity)
        draws = [policy.next_gap_ms() for _ in range(n)]
        return sum(g > hi for g in draws) / n

    clean = think_rate(0.0)
    severe = think_rate(1.0)  # 2x the clean rate statistically
    assert 0.02 <= clean <= 0.08
    assert 2 * clean * 0.6 <= severe <= 2 * clean * 1.4


def test_fast_response_floor_lowers_with_severity() -> None:
    """Fast-path floor drops from 80 ms toward 60 ms as severity rises."""
    lo = DEFAULT_GAP_RANGE_MS[0]
    mild = TurnPolicy(VirtualClock(), rng_seed=5, fast_response_prob=1.0, noise_severity=0.5)
    mild_gaps = [mild.next_gap_ms() for _ in range(50)]
    assert all(70.0 <= g < lo for g in mild_gaps)

    severe = TurnPolicy(VirtualClock(), rng_seed=5, fast_response_prob=1.0, noise_severity=1.0)
    severe_gaps = [severe.next_gap_ms() for _ in range(50)]
    assert all(60.0 <= g < lo for g in severe_gaps)
    # At least one draw lands below the old 80 ms floor at severity 1.
    assert any(g < 80.0 for g in severe_gaps)


def test_default_severity_keeps_legacy_gap_behavior() -> None:
    """noise_severity defaults to 0: same seed => identical gap sequence as a
    pre-F1 policy (replay determinism)."""
    legacy_draws = []
    rng = random.Random(42)
    lo, hi = DEFAULT_GAP_RANGE_MS
    for _ in range(30):
        roll = rng.random()
        if roll < 0.10:
            floor = min(80.0, float(lo))
            legacy_draws.append(rng.uniform(floor, float(lo)))
        elif roll < 0.15:
            legacy_draws.append(rng.uniform(2000.0, 4000.0))
        else:
            mu = 0.5 * (math.log(lo) + math.log(hi))
            sigma = max(math.log(hi / lo) / 4.0, 0.0)
            legacy_draws.append(min(max(rng.lognormvariate(mu, sigma), float(lo)), float(hi)))

    policy = TurnPolicy(VirtualClock(), rng_seed=42)
    assert [policy.next_gap_ms() for _ in range(30)] == legacy_draws


# ----------------------------------------------------- G2 persona presets


def test_gap_range_for_persona_behavior_presets() -> None:
    """Coupled persona ids (G2) take precedence over the patience mapping."""
    assert gap_range_for_persona(Persona(persona_id="x-aggressive-impatient-2")) == (80, 200)
    assert gap_range_for_persona(Persona(persona_id="elderly-slow", patience="patient")) == (
        900,
        2200,
    )
    # Preset without a gap band falls through to the patience mapping.
    assert gap_range_for_persona(
        Persona(persona_id="forgetful-disorganized", patience="patient")
    ) == (600, 900)
    # Plain personas keep the legacy mapping.
    assert gap_range_for_persona(Persona(persona_id="p9", patience="impatient")) == (150, 300)
    assert gap_range_for_persona(None) == DEFAULT_GAP_RANGE_MS


def test_turn_policy_uses_preset_gap_band() -> None:
    policy = TurnPolicy(
        VirtualClock(), rng_seed=1, persona=Persona(persona_id="scenario-aggressive-impatient")
    )
    assert policy.gap_range_ms == (80, 200)
    # Explicit gap_ms still overrides everything.
    explicit = TurnPolicy(
        VirtualClock(),
        rng_seed=1,
        persona=Persona(persona_id="elderly-slow"),
        gap_ms=(10, 20),
    )
    assert explicit.gap_range_ms == (10, 20)


async def test_agent_finished_after_speech_end_plus_gap() -> None:
    clock = VirtualClock()
    playout = FakePlayout(playing=True)  # agent already speaking at arming
    seed = 42
    policy = TurnPolicy(clock, rng_seed=seed)

    task = asyncio.create_task(policy.wait_for_turn(playout))
    await spin()
    assert not task.done()

    # Agent speaks for 500 ms of virtual time, then finishes.
    clock.advance(500.0)
    await spin()
    assert not task.done()
    playout.end_speech()
    await spin()
    assert not task.done()  # gap not yet elapsed

    # Mirror the seeded draw: same seed => identical next_gap_ms sequence.
    expected_gap = TurnPolicy(VirtualClock(), rng_seed=seed).next_gap_ms()
    clock.advance(expected_gap - 1.0)
    await spin()
    assert not task.done()
    clock.advance(1.0)
    await spin()
    assert task.done()
    assert task.result() is TurnTrigger.AGENT_FINISHED
    assert clock.now_ms() == pytest.approx(500.0 + expected_gap)


async def test_agent_finished_when_speech_starts_late() -> None:
    clock = VirtualClock()
    playout = FakePlayout(playing=False)
    seed = 3
    policy = TurnPolicy(clock, rng_seed=seed, poll_ms=10.0, agent_silence_timeout_ms=10_000.0)

    task = asyncio.create_task(policy.wait_for_turn(playout))
    await spin()
    # Agent starts speaking 40 ms in — well before the timeout.
    for _ in range(4):
        clock.advance(10.0)
        await spin()
    playout.start_speech()
    clock.advance(10.0)  # next poll observes speech
    await spin()
    playout.end_speech()
    await spin()

    expected_gap = TurnPolicy(VirtualClock(), rng_seed=seed).next_gap_ms()
    clock.advance(expected_gap)
    await spin()
    assert task.result() is TurnTrigger.AGENT_FINISHED


async def test_agent_silent_timeout_at_exactly_timeout() -> None:
    clock = VirtualClock()
    playout = FakePlayout(playing=False)  # agent never speaks
    policy = TurnPolicy(clock, rng_seed=1, agent_silence_timeout_ms=10_000.0, poll_ms=100.0)

    trigger, elapsed_ms = await drive(clock, policy.wait_for_turn(playout), step_ms=100.0)
    assert trigger is TurnTrigger.AGENT_SILENT_TIMEOUT
    assert elapsed_ms == pytest.approx(10_000.0)  # fires at exactly the timeout


async def test_barge_in_fires_at_fraction_of_utterance() -> None:
    clock = VirtualClock()
    playout = FakePlayout(playing=True)
    policy = TurnPolicy(clock, rng_seed=1, barge_in_hook=lambda: 0.5)

    task = asyncio.create_task(policy.wait_for_turn(playout, utterance_duration_ms=2_000.0))
    await spin()
    clock.advance(999.0)
    await spin()
    assert not task.done()
    clock.advance(1.0)  # 0.5 x 2000 ms = 1000 ms into the utterance
    await spin()
    assert task.done()
    assert task.result() is TurnTrigger.BARGE_IN
    assert clock.now_ms() == pytest.approx(1_000.0)


async def test_barge_in_hook_returning_none_falls_through() -> None:
    clock = VirtualClock()
    playout = FakePlayout(playing=True)
    seed = 5
    policy = TurnPolicy(clock, rng_seed=seed, barge_in_hook=lambda: None)

    task = asyncio.create_task(policy.wait_for_turn(playout, utterance_duration_ms=2_000.0))
    await spin()
    playout.end_speech()
    await spin()
    expected_gap = TurnPolicy(VirtualClock(), rng_seed=seed).next_gap_ms()
    clock.advance(expected_gap)
    await spin()
    assert task.result() is TurnTrigger.AGENT_FINISHED


async def test_barge_in_without_duration_skips_hook() -> None:
    """No duration input => hook not consulted; normal finish path."""
    clock = VirtualClock()
    playout = FakePlayout(playing=True)
    seed = 9
    hook_calls: list[bool] = []

    def hook() -> float:
        hook_calls.append(True)
        return 0.5

    policy = TurnPolicy(clock, rng_seed=seed, barge_in_hook=hook)
    task = asyncio.create_task(policy.wait_for_turn(playout))
    await spin()
    playout.end_speech()
    await spin()
    expected_gap = TurnPolicy(VirtualClock(), rng_seed=seed).next_gap_ms()
    clock.advance(expected_gap)
    await spin()
    assert task.result() is TurnTrigger.AGENT_FINISHED
    assert hook_calls == []


# ------------------------------------------------------------ backchannels


def test_backchannel_default_prob_never_fires() -> None:
    bp = BackchannelPolicy(random.Random(1))
    assert bp.prob == 0.0
    assert all(bp.maybe() is None for _ in range(200))


def test_backchannel_tokens_and_determinism() -> None:
    always = BackchannelPolicy(random.Random(4), prob=1.0)
    fired = [always.maybe() for _ in range(100)]
    assert set(fired) <= {"mm-hm", "yeah", "okay", "right"}
    assert BACKCHANNEL_TOKENS == ("mm-hm", "yeah", "okay", "right")

    again = BackchannelPolicy(random.Random(4), prob=1.0)
    assert [again.maybe() for _ in range(100)] == fired  # same seed => same seq


def test_backchannel_rate_tracks_prob() -> None:
    bp = BackchannelPolicy(random.Random(8), prob=0.4)
    n = 2000
    hits = sum(bp.maybe() is not None for _ in range(n))
    assert 0.32 <= hits / n <= 0.48
