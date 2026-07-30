"""Unit tests for the NO-VAD turn policy (task 4.3). VirtualClock throughout."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Coroutine
from typing import Any

import pytest
from audiobus.types import VirtualClock
from eval_schemas.scenario import Persona
from trial_worker.simulator import TurnPolicy, TurnTrigger, gap_range_for_persona
from trial_worker.simulator.policy import DEFAULT_GAP_RANGE_MS, AgentPlayout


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
    a = TurnPolicy(clock, rng_seed=42, gap_ms=(150, 300))
    b = TurnPolicy(clock, rng_seed=42, gap_ms=(150, 300))
    c = TurnPolicy(clock, rng_seed=7, gap_ms=(150, 300))

    seq_a = [a.next_gap_ms() for _ in range(20)]
    seq_b = [b.next_gap_ms() for _ in range(20)]
    seq_c = [c.next_gap_ms() for _ in range(20)]

    assert all(150 <= g <= 300 for g in seq_a)
    assert seq_a == seq_b  # same seed -> same gap sequence
    assert seq_a != seq_c  # different seed -> different sequence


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

    expected_gap = random.Random(seed).uniform(*DEFAULT_GAP_RANGE_MS)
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
    policy = TurnPolicy(clock, rng_seed=3, poll_ms=10.0, agent_silence_timeout_ms=10_000.0)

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

    expected_gap = random.Random(3).uniform(*DEFAULT_GAP_RANGE_MS)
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
    clock.advance(random.Random(seed).uniform(*DEFAULT_GAP_RANGE_MS))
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
    clock.advance(random.Random(seed).uniform(*DEFAULT_GAP_RANGE_MS))
    await spin()
    assert task.result() is TurnTrigger.AGENT_FINISHED
    assert hook_calls == []
