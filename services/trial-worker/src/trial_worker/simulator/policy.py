"""NO-VAD turn policy for the user simulator (spec §7.4, task 4.3).

The simulator is the one place in the bench with **no VAD at all** (running a
second VAD against Gemini's semantic VAD creates a false-positive race — §8
corruption type 2). Turn-taking is playout-driven: the simulator speaks when

(a) the playback clock reports agent speech end + a persona-dependent gap
    (150–900 ms, seeded-deterministic),
(b) a barge-in trigger fires (armed in Phase 11), or
(c) an agent-silence timeout elapses (agent never responded; take the turn
    after 10 s — feeds the Conversation Completion component of Turn-Taking).

All timing goes through the injected :class:`~audiobus.types.Clock`, so the
policy is deterministic under ``VirtualClock``.
"""

from __future__ import annotations

import enum
import random
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from audiobus.types import Clock
from eval_schemas.scenario import Persona

#: patience -> (min_gap_ms, max_gap_ms) after agent speech end.
GAP_RANGES_MS: dict[str, tuple[int, int]] = {
    "impatient": (150, 300),
    "patient": (600, 900),
}
DEFAULT_GAP_RANGE_MS: tuple[int, int] = (300, 600)

AGENT_SILENCE_TIMEOUT_MS_DEFAULT = 10_000.0


def gap_range_for_persona(persona: Persona | None) -> tuple[int, int]:
    """Map persona patience to the post-speech gap range (spec §7.4)."""
    if persona is None or persona.patience is None:
        return DEFAULT_GAP_RANGE_MS
    return GAP_RANGES_MS.get(persona.patience, DEFAULT_GAP_RANGE_MS)


class TurnTrigger(enum.Enum):
    """Why the simulator is taking its turn now."""

    AGENT_FINISHED = "agent_finished"  # agent_speech_end + persona gap
    AGENT_SILENT_TIMEOUT = "agent_silent_timeout"  # agent never spoke
    BARGE_IN = "barge_in"  # scripted interruption mid-utterance (Phase 11)


@runtime_checkable
class AgentPlayout(Protocol):
    """Exactly what the policy needs from the downhill playout (§7.3 queue).

    ``audiobus.playout.PlayoutQueue`` provides ``is_playing`` natively;
    ``wait_agent_speech_end`` is a thin awaitable the Phase-4.4 wiring builds
    from the queue's ``agent_speech_end``/``interrupted`` events (e.g. an
    ``asyncio.Event`` set by the event sink). It must resolve once the
    current agent utterance finishes playing out (or is flushed).
    """

    @property
    def is_playing(self) -> bool: ...

    async def wait_agent_speech_end(self) -> None: ...


class TurnPolicy:
    """Decides *when* the simulator speaks. Never *what* (that is the brain)."""

    def __init__(
        self,
        clock: Clock,
        rng_seed: int,
        *,
        persona: Persona | None = None,
        gap_ms: tuple[int, int] | None = None,
        agent_silence_timeout_ms: float = AGENT_SILENCE_TIMEOUT_MS_DEFAULT,
        poll_ms: float = 10.0,
        barge_in_hook: Callable[[], float | None] | None = None,
    ) -> None:
        """
        Args:
            clock: sole time source (WallClock in trials, VirtualClock in tests).
            rng_seed: seeds the gap RNG; same seed => same gap sequence.
            persona: used to derive the gap range from patience when
                ``gap_ms`` is not given.
            gap_ms: explicit (min, max) post-speech gap in ms; overrides the
                persona mapping.
            agent_silence_timeout_ms: how long to wait for agent speech to
                *start* before taking the turn anyway.
            poll_ms: speech-start polling granularity on the injected clock.
            barge_in_hook: optional; when set and it returns a fraction ``f``
                for the current turn, the policy fires ``BARGE_IN`` at
                ``f x utterance duration`` instead of waiting for speech end.
                Armed in Phase 11; slot + timing math exist now.
        """
        self._clock = clock
        self._gap_range_ms = gap_ms if gap_ms is not None else gap_range_for_persona(persona)
        self._silence_timeout_ms = agent_silence_timeout_ms
        self._poll_ms = poll_ms
        self._rng = random.Random(rng_seed)
        self.barge_in_hook = barge_in_hook

    @property
    def gap_range_ms(self) -> tuple[int, int]:
        return self._gap_range_ms

    def next_gap_ms(self) -> float:
        """Draw the next persona gap (seeded-deterministic sequence)."""
        lo, hi = self._gap_range_ms
        return self._rng.uniform(lo, hi)

    async def wait_for_turn(
        self,
        playout: AgentPlayout,
        *,
        utterance_duration_ms: float | None = None,
    ) -> TurnTrigger:
        """Block until it is the simulator's turn to speak.

        Args:
            playout: the agent-side playout (see :class:`AgentPlayout`).
            utterance_duration_ms: expected playout duration of the agent's
                current utterance, required only for the barge-in path (the
                bus cannot always know total duration up front; explicit
                input keeps the math honest). Ignored when no barge-in fires.
        """
        if not playout.is_playing and not await self._wait_for_speech_start(playout):
            return TurnTrigger.AGENT_SILENT_TIMEOUT
        speech_observed_at_ms = self._clock.now_ms()

        if self.barge_in_hook is not None and utterance_duration_ms is not None:
            fraction = self.barge_in_hook()
            if fraction is not None:
                target_ms = speech_observed_at_ms + fraction * utterance_duration_ms
                delay_ms = target_ms - self._clock.now_ms()
                if delay_ms > 0:
                    await self._clock.sleep_ms(delay_ms)
                return TurnTrigger.BARGE_IN

        await playout.wait_agent_speech_end()
        await self._clock.sleep_ms(self.next_gap_ms())
        return TurnTrigger.AGENT_FINISHED

    async def _wait_for_speech_start(self, playout: AgentPlayout) -> bool:
        """Poll (on the injected clock) until agent speech starts or timeout."""
        deadline_ms = self._clock.now_ms() + self._silence_timeout_ms
        while True:
            if playout.is_playing:
                return True
            remaining_ms = deadline_ms - self._clock.now_ms()
            if remaining_ms <= 0:
                return False
            await self._clock.sleep_ms(min(self._poll_ms, remaining_ms))
