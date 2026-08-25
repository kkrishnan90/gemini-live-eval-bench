"""Unit tests for Phase 3 turn-taking dynamics: Ex-Gaussian FTO turn delay sampling,
cognitive think-pauses for alphanumeric entities, and the BackchannelPolicy micro-continuer engine.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Coroutine
from typing import Any

import numpy as np
import pytest
from audiobus.types import VirtualClock
from eval_schemas.scenario import Persona
from trial_worker.simulator import (
    AgentPlayout,
    BackchannelPolicy,
    TurnPolicy,
    TurnTrigger,
    cognitive_think_pause,
    ex_gaussian_variate,
    has_alphanumeric_entity,
    sample_fto,
)
from trial_worker.simulator.policy import BACKCHANNEL_TOKENS


class FakePlayout:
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
    task = asyncio.create_task(coro)
    await spin()
    while not task.done():
        clock.advance(step_ms)
        await spin()
    return task.result(), clock.now_ms()


# --------------------------------------------------- Ex-Gaussian FTO Sampling


class TestExGaussianFtoSampling:
    def test_ex_gaussian_distribution_modal_gap_and_positive_skew(self):
        rng = random.Random(42)
        n = 10_000
        samples = [ex_gaussian_variate(rng, mu=150.0, sigma=80.0, tau=350.0) for _ in range(n)]

        mean_val = float(np.mean(samples))
        # Theoretical mean = mu + tau = 150 + 350 = 500 ms
        assert mean_val == pytest.approx(500.0, abs=20.0)

        # Histogram to find the mode (bin width 50 ms)
        counts, bin_edges = np.histogram(samples, bins=np.arange(0, 2000, 50))
        mode_bin_idx = np.argmax(counts)
        mode_estimate = 0.5 * (bin_edges[mode_bin_idx] + bin_edges[mode_bin_idx + 1])
        # Modal gap targets the biological ~200-280 ms gap region
        assert 150.0 <= mode_estimate <= 300.0

        # Positive skewness: mean > median > mode
        median_val = float(np.median(samples))
        assert mean_val > median_val > mode_estimate

    def test_sample_fto_dialog_act_conditioning(self):
        rng = random.Random(10)
        # Confirmations / answers: tighter, faster responses (~100-300 ms)
        fast_draws = [sample_fto(rng, dialog_act="confirmation") for _ in range(200)]
        fast_median = float(np.median(fast_draws))
        assert 150.0 <= fast_median <= 350.0

        # Dispreferreds / refusals: slower, delayed responses (~700-1200 ms)
        dispreferred_draws = [sample_fto(rng, dialog_act="dispreferred") for _ in range(200)]
        disp_median = float(np.median(dispreferred_draws))
        assert 650.0 <= disp_median <= 1200.0
        assert disp_median > fast_median

    def test_sample_fto_determinism_with_seed(self):
        draws1 = [sample_fto(7) for _ in range(20)]
        draws2 = [sample_fto(7) for _ in range(20)]
        assert draws1 == draws2

    def test_turn_policy_fto_sampling_mode(self):
        clock = VirtualClock()
        policy = TurnPolicy(clock, rng_seed=42, use_fto=True)
        gaps = [policy.next_gap_ms() for _ in range(500)]
        assert any(g > 0 for g in gaps)
        # Median FTO is around 350-500 ms
        med = float(np.median(gaps))
        assert 300.0 <= med <= 600.0

        # Explicit dialog act passed to policy.next_gap_ms
        fast_gaps = [policy.next_gap_ms(dialog_act="answer") for _ in range(500)]
        fast_med = float(np.median(fast_gaps))
        assert fast_med < med


# --------------------------------------------------- Alphanumeric Think-Pauses


class TestAlphanumericThinkPauses:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("My confirmation code is X9K2L", True),
            ("Flight UA482 to Chicago", True),
            ("Policy number POL-481920", True),
            ("Tracking number is 492019482", True),
            ("Ref ID: AB-12", True),
            ("Yes, that is correct.", False),
            ("Hello how can I help you today?", False),
            ("I want to book a flight to Seattle.", False),
            ("", False),
            (None, False),
        ],
    )
    def test_alphanumeric_entity_detection(self, text: str | None, expected: bool):
        assert has_alphanumeric_entity(text) is expected

    def test_cognitive_think_pause_duration_range(self):
        rng = random.Random(123)
        pauses = [cognitive_think_pause(rng) for _ in range(100)]
        assert all(2000.0 <= p <= 4000.0 for p in pauses)
        assert min(pauses) < 2500.0
        assert max(pauses) > 3500.0

    def test_turn_policy_next_gap_with_alphanumeric_triggers_think_pause(self):
        clock = VirtualClock()
        policy = TurnPolicy(clock, rng_seed=99)

        # Explicit flag
        for _ in range(20):
            gap = policy.next_gap_ms(has_alphanumeric=True)
            assert 2000.0 <= gap <= 4000.0

        # Detected via text
        for _ in range(20):
            gap = policy.next_gap_ms(text="My policy is POL-998821")
            assert 2000.0 <= gap <= 4000.0

    async def test_wait_for_turn_with_alphanumeric_entity(self):
        clock = VirtualClock()
        playout = FakePlayout(playing=True)
        policy = TurnPolicy(clock, rng_seed=5)

        task = asyncio.create_task(
            policy.wait_for_turn(playout, text="Reservation AA-94821")
        )
        await spin()
        clock.advance(100.0)
        playout.end_speech()
        await spin()

        # Should not resolve before 2000 ms of gap
        clock.advance(1900.0)
        await spin()
        assert not task.done()

        # Resolves within 4000 ms total gap
        clock.advance(2100.0)
        await spin()
        assert task.done()
        assert task.result() is TurnTrigger.AGENT_FINISHED


# --------------------------------------------------- BackchannelPolicy / Micro-Continuer Engine


class TestBackchannelMicroContinuer:
    def test_micro_continuer_tokens_and_intensity(self):
        bp = BackchannelPolicy(rng=42, prob=1.0, intensity=0.4)
        assert bp.intensity == 0.4
        assert bp.tokens == BACKCHANNEL_TOKENS
        token = bp.maybe()
        assert token in ("mm-hm", "yeah", "okay", "right")

    def test_monologue_duration_increases_backchannel_probability(self):
        # prob = 0.20
        bp = BackchannelPolicy(rng=random.Random(123), prob=0.20)
        n = 1000

        # Short speech (<3s): base rate (~20%)
        short_hits = sum(bp.maybe(monologue_duration_ms=1500.0) is not None for _ in range(n))
        short_rate = short_hits / n
        assert 0.16 <= short_rate <= 0.25

        # Long monologue (7s): scaled rate (~40%)
        long_hits = sum(bp.maybe(monologue_duration_ms=7000.0) is not None for _ in range(n))
        long_rate = long_hits / n
        assert long_rate > short_rate
        assert 0.30 <= long_rate <= 0.50

    def test_should_backchannel_cadence(self):
        bp = BackchannelPolicy(rng=random.Random(1), prob=0.5)
        # Below 2500 ms: never backchannels
        assert not bp.should_backchannel(monologue_duration_ms=1000.0)
        assert not bp.should_backchannel(monologue_duration_ms=2000.0)

        # Above 2500 ms: can backchannel
        calls = [bp.should_backchannel(monologue_duration_ms=4000.0) for _ in range(100)]
        assert any(calls)

    def test_schedule_backchannel_non_colliding_placement(self):
        bp = BackchannelPolicy(rng=random.Random(99), prob=1.0)
        utterance_dur = 5000.0  # 5 second agent utterance
        offsets = [bp.schedule_backchannel(utterance_dur) for _ in range(100)]
        assert all(o is not None for o in offsets)
        # All offsets are strictly within [1200 ms, 4400 ms] — inside the monologue
        assert all(1200.0 <= o <= 4400.0 for o in offsets if o is not None)
