"""NO-VAD turn policy for the user simulator (spec §7.4, task 4.3).

The simulator is the one place in the bench with **no VAD at all** (running a
second VAD against Gemini's semantic VAD creates a false-positive race — §8
corruption type 2). Turn-taking is playout-driven: the simulator speaks when

(a) the playback clock reports agent speech end + a persona-dependent gap,
    drawn log-normal inside the persona band (D-GAPS) or via Ex-Gaussian FTO
    sampling (biological ~200 ms modal gap with positive skewness);
(b) a barge-in trigger fires (scripted hook and/or spontaneous, Phase 11 +
    D-BARGEIN), or
(c) an agent-silence timeout elapses (agent never responded; take the turn
    after 10 s — feeds the Conversation Completion component of Turn-Taking).

All timing goes through the injected :class:`~audiobus.types.Clock`, so the
policy is deterministic under ``VirtualClock``.
"""

from __future__ import annotations

import enum
import math
import random
import re
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from audiobus.types import Clock
from eval_schemas.scenario import Persona

from trial_worker.tts.registry import PERSONA_BEHAVIOR_PRESETS

#: patience -> (min_gap_ms, max_gap_ms) after agent speech end.
GAP_RANGES_MS: dict[str, tuple[int, int]] = {
    "impatient": (150, 300),
    "patient": (600, 900),
}
DEFAULT_GAP_RANGE_MS: tuple[int, int] = (300, 600)

AGENT_SILENCE_TIMEOUT_MS_DEFAULT = 10_000.0

#: Floor for fast-response gaps (<100 ms feels instant yet stays audible).
_FAST_RESPONSE_FLOOR_MS = 80.0

#: Fast-response floor at noise severity 1.0 (F1): severe noise shortens the
#: floor to 60 ms so callers cut in even sooner against loud beds.
_FAST_RESPONSE_FLOOR_SEVERE_MS = 60.0

#: Ceiling on the noise-scaled spontaneous barge-in probability (F1):
#: even under heavy noise the caller never interrupts more than ~1/3 of turns.
_MAX_EFFECTIVE_SPONTANEOUS_PROB = 0.35

#: Total think-pause duration range (D-GAPS: occasional 2–4 s pauses).
_THINK_PAUSE_RANGE_MS = (2000.0, 4000.0)

#: Spontaneous barge-in lands at 15–60% into the agent utterance.
_SPONTANEOUS_FRACTION_RANGE = (0.15, 0.6)

#: Short acknowledgment tokens spoken during agent playout (D-BACKCHANNEL).
BACKCHANNEL_TOKENS: tuple[str, ...] = ("mm-hm", "yeah", "okay", "right")

#: Regex matching alphanumeric entities (e.g., flight numbers "UA482", confirmation
#: codes "X9K2L", policy numbers "POL-481920", or long digit runs >= 5 digits).
_ALPHANUMERIC_ENTITY_RE = re.compile(
    r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{3,}\b|\b\d{5,}\b"
)


def has_alphanumeric_entity(text: str | None) -> bool:
    """True if text contains long alphanumeric entities (codes, IDs, digit runs)."""
    if not text:
        return False
    return bool(_ALPHANUMERIC_ENTITY_RE.search(text))


def cognitive_think_pause(rng: random.Random | int | str | None = None) -> float:
    """Draw a 2-4 s cognitive think-pause (in ms) when looking up/reciting entities."""
    if rng is None:
        r = random.Random()
    elif isinstance(rng, random.Random):
        r = rng
    elif isinstance(rng, int):
        r = random.Random(rng)
    elif isinstance(rng, str):
        import zlib
        r = random.Random(zlib.crc32(rng.encode("utf-8")))
    else:
        r = random.Random()
    return r.uniform(*_THINK_PAUSE_RANGE_MS)


def ex_gaussian_variate(
    rng: random.Random,
    mu: float = 150.0,
    sigma: float = 80.0,
    tau: float = 350.0,
) -> float:
    """Draw one sample from an Ex-Gaussian (Exponentially Modified Gaussian) distribution.

    Z = X + Y where X ~ N(mu, sigma^2) and Y ~ Exp(1/tau).
    Target defaults (mu=150 ms, sigma=80 ms, tau=350 ms) yield the biological
    ~200 ms modal gap with human-like positive skewness.
    """
    x = rng.gauss(mu, sigma)
    y = rng.expovariate(1.0 / tau) if tau > 0.0 else 0.0
    return x + y


def sample_fto(
    rng: random.Random | int | str | None = None,
    *,
    mu: float = 150.0,
    sigma: float = 80.0,
    tau: float = 350.0,
    dialog_act: str | None = None,
    min_gap_ms: float = 0.0,
    max_gap_ms: float = 4000.0,
) -> float:
    """Sample a Floor Transfer Offset (FTO) turn delay in ms.

    Targets the biological ~200 ms modal gap with positive skewness
    (mu=150 ms, sigma=80 ms, tau=350 ms).

    Conditioned on dialog_act (if specified):
      - "confirmation" / "answer" / "fast" / "agree": tighter, faster response (100-300 ms).
      - "dispreferred" / "refusal" / "correction" / "disagree": delayed response (700-1200 ms).
      - default / neutral: biological ~200 ms modal gap.
    """
    if rng is None:
        r = random.Random()
    elif isinstance(rng, (int, str)):
        r = random.Random(rng)
    else:
        r = rng

    if dialog_act in ("confirmation", "answer", "fast", "agree"):
        mu, sigma, tau = 100.0, 40.0, 150.0
    elif dialog_act in ("dispreferred", "refusal", "correction", "disagree"):
        mu, sigma, tau = 500.0, 100.0, 400.0

    val = ex_gaussian_variate(r, mu=mu, sigma=sigma, tau=tau)
    return float(min(max(val, min_gap_ms), max_gap_ms))


def gap_range_for_persona(persona: Persona | None) -> tuple[int, int]:
    """Map persona patience to the post-speech gap range (spec §7.4).

    Coupled persona-behavior presets (G2) take precedence over the patience
    mapping: a persona whose id contains e.g. ``aggressive-impatient`` gets
    that preset's tighter gap band regardless of its patience trait.
    """
    if persona is None:
        return DEFAULT_GAP_RANGE_MS
    for preset_id, preset in PERSONA_BEHAVIOR_PRESETS.items():
        if preset_id in persona.persona_id and "gap_range_ms" in preset:
            return preset["gap_range_ms"]
    if persona.patience is None:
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


def _lognormal_params(band_ms: tuple[float, float]) -> tuple[float, float]:
    """Derive log-normal mu/sigma so the median sits at the band's geometric
    center and ±2 sigma roughly span the band (D-GAPS)."""
    lo, hi = float(band_ms[0]), float(band_ms[1])
    if hi < lo:
        hi = lo
    if hi <= 0.0:
        return math.log(max(lo, 1.0)), 0.0
    mu = 0.5 * (math.log(lo) + math.log(hi))
    sigma = max(math.log(hi / lo) / 4.0, 0.0)
    return mu, sigma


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
        think_pause_prob: float = 0.05,
        fast_response_prob: float = 0.10,
        spontaneous_barge_in_prob: float = 0.0,
        noise_severity: float = 0.0,
        use_fto: bool = False,
        fto_params: tuple[float, float, float] = (150.0, 80.0, 350.0),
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
            think_pause_prob: chance per turn that the post-speech gap becomes
                a long "thinking" pause totalling 2–4 s (D-GAPS).
            fast_response_prob: chance per turn of replying fast — below the
                persona band minimum, down to an 80 ms floor (D-GAPS).
            spontaneous_barge_in_prob: persona-driven chance per utterance of
                interrupting mid-playout (D-BARGEIN); consult via
                :meth:`maybe_spontaneous_fraction` and merge with the scripted
                hook in the worker.
            noise_severity: 0..1 SNR-derived noise level (F1; worker computes
                ``clamp((15 - snr_db) / 15, 0, 1)``). Scales the effective
                spontaneous barge-in probability (see
                :attr:`effective_spontaneous_prob`), widens think-pause odds
                by ``x(1 + severity)``, and lowers the fast-response floor
                from 80 ms toward 60 ms. 0 keeps legacy behavior exactly.
            use_fto: when True, gap draws sample from the Ex-Gaussian FTO
                distribution targeting biological ~200 ms modal turn-taking.
            fto_params: (mu, sigma, tau) parameters for Ex-Gaussian sampling.
        """
        self._clock = clock
        self._gap_range_ms = gap_ms if gap_ms is not None else gap_range_for_persona(persona)
        self._silence_timeout_ms = agent_silence_timeout_ms
        self._poll_ms = poll_ms
        self._rng = random.Random(rng_seed)
        self.barge_in_hook = barge_in_hook
        self.think_pause_prob = think_pause_prob
        self.fast_response_prob = fast_response_prob
        self.spontaneous_barge_in_prob = spontaneous_barge_in_prob
        self.noise_severity = min(max(noise_severity, 0.0), 1.0)
        self._use_fto = use_fto
        self._fto_params = fto_params

    @property
    def gap_range_ms(self) -> tuple[int, int]:
        return self._gap_range_ms

    @property
    def effective_spontaneous_prob(self) -> float:
        """Spontaneous barge-in probability actually consulted this turn (F1).

        The persona's base ``spontaneous_barge_in_prob`` scales linearly with
        noise: ``base x (0.5 + 2.5 x severity)``, clamped to [0, 0.35]. At
        severity 0 that HALVES the base (a noisy line is not required for
        interruptions to exist); at severity 1 a base >= 0.14 saturates at
        the 0.35 ceiling.
        """
        scaled = self.spontaneous_barge_in_prob * (0.5 + 2.5 * self.noise_severity)
        return min(max(scaled, 0.0), _MAX_EFFECTIVE_SPONTANEOUS_PROB)

    def sample_fto(
        self,
        dialog_act: str | None = None,
        *,
        min_gap_ms: float = 0.0,
        max_gap_ms: float = 4000.0,
    ) -> float:
        """Sample an Ex-Gaussian FTO turn delay using this policy's seeded RNG."""
        mu, sigma, tau = self._fto_params
        return sample_fto(
            self._rng,
            mu=mu,
            sigma=sigma,
            tau=tau,
            dialog_act=dialog_act,
            min_gap_ms=min_gap_ms,
            max_gap_ms=max_gap_ms,
        )

    def next_gap_ms(
        self,
        *,
        has_alphanumeric: bool = False,
        text: str | None = None,
        dialog_act: str | None = None,
        use_fto: bool | None = None,
    ) -> float:
        """Draw the next persona gap (seeded-deterministic sequence, D-GAPS).

        - If ``has_alphanumeric`` is True or ``text`` contains an alphanumeric entity,
          returns a cognitive think-pause (2–4 s) for lookup/recitation.
        - If ``use_fto`` is True (or policy enabled with use_fto=True), samples
          from the biological Ex-Gaussian FTO distribution (~200 ms modal gap).
        - Otherwise: base draw is log-normal clipped to the persona band (median at the
          geometric center); with the (noise-widened) think-pause probability it
          is replaced by a long 2–4 s pause, with ``fast_response_prob`` it
          drops below the band minimum down to the noise-scaled floor.
        """
        if has_alphanumeric or has_alphanumeric_entity(text):
            return self._rng.uniform(*_THINK_PAUSE_RANGE_MS)

        should_fto = self._use_fto if use_fto is None else use_fto
        if should_fto:
            return self.sample_fto(dialog_act=dialog_act)

        lo, hi = self._gap_range_ms
        think_prob = self.think_pause_prob * (1.0 + self.noise_severity)
        roll = self._rng.random()
        if roll < self.fast_response_prob:
            floor = min(
                _FAST_RESPONSE_FLOOR_MS
                + (_FAST_RESPONSE_FLOOR_SEVERE_MS - _FAST_RESPONSE_FLOOR_MS) * self.noise_severity,
                float(lo),
            )
            return self._rng.uniform(floor, float(lo))
        if roll < self.fast_response_prob + think_prob:
            return self._rng.uniform(*_THINK_PAUSE_RANGE_MS)
        mu, sigma = _lognormal_params((lo, hi))
        gap = self._rng.lognormvariate(mu, sigma)
        return min(max(gap, float(lo)), float(hi))

    def maybe_spontaneous_fraction(self, utterance_duration_ms: float | None) -> float | None:
        """Persona-driven spontaneous barge-in slot (D-BARGEIN, F1-scaled).

        With :attr:`effective_spontaneous_prob` chance (the persona base
        scaled by noise severity and clamped), returns a uniform fraction in
        [0.15, 0.6] marking where in the agent's current utterance to cut in;
        otherwise ``None``. The worker merges this with any scripted barge-in
        hook (max-rule). Returns ``None`` without consuming RNG when there is
        no utterance duration to target.
        """
        if not utterance_duration_ms or utterance_duration_ms <= 0.0:
            return None
        if self._rng.random() >= self.effective_spontaneous_prob:
            return None
        return self._rng.uniform(*_SPONTANEOUS_FRACTION_RANGE)

    async def wait_for_turn(
        self,
        playout: AgentPlayout,
        *,
        utterance_duration_ms: float | None = None,
        has_alphanumeric: bool = False,
        text: str | None = None,
        dialog_act: str | None = None,
    ) -> TurnTrigger:
        """Block until it is the simulator's turn to speak.

        Args:
            playout: the agent-side playout (see :class:`AgentPlayout`).
            utterance_duration_ms: expected playout duration of the agent's
                current utterance, required only for the barge-in path (the
                bus cannot always know total duration up front; explicit
                input keeps the math honest). Ignored when no barge-in fires.
            has_alphanumeric: True if caller is looking up/reciting alphanumeric code.
            text: optional caller text to inspect for alphanumeric entities.
            dialog_act: optional dialog act conditioning for turn delay.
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
        gap = self.next_gap_ms(has_alphanumeric=has_alphanumeric, text=text, dialog_act=dialog_act)
        await self._clock.sleep_ms(gap)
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


class BackchannelPolicy:
    """Short acknowledgment tokens spoken during agent playout (D-BACKCHANNEL).

    Acts as a micro-continuer engine: emits low-intensity acknowledgments ("mm-hm",
    "yeah", "okay", "right") during agent speech without seizing the floor or
    interrupting the agent.

    ``prob=0`` (default) keeps the old zero-backchannel behavior; trials flip
    it on behind the ``enable_backchannels`` flag so metrics can't silently
    shift. Draws come from the injected seeded RNG only when consulted.
    """

    tokens: tuple[str, ...] = BACKCHANNEL_TOKENS

    def __init__(
        self,
        rng: random.Random | str | int,
        prob: float = 0.0,
        *,
        tokens: tuple[str, ...] = BACKCHANNEL_TOKENS,
        intensity: float = 0.5,
    ) -> None:
        """
        Args:
            rng: seeded source of randomness (per trial).
            prob: chance per consultation of emitting a backchannel token.
            tokens: tuple of short micro-continuer acknowledgment tokens.
            intensity: low-intensity delivery volume/emphasis scale (0.0 to 1.0).
        """
        if isinstance(rng, (str, int)):
            self._rng = random.Random(rng)
        else:
            self._rng = rng
        self.prob = prob
        self.tokens = tokens
        self.intensity = min(max(intensity, 0.0), 1.0)

    def maybe(self, monologue_duration_ms: float | None = None) -> str | None:
        """A short token ("mm-hm" ...) or ``None`` this time.

        If ``monologue_duration_ms`` is provided, evaluates whether the agent
        has spoken long enough (>3 s) to scale the micro-continuer probability.
        """
        effective_prob = self.prob
        if monologue_duration_ms is not None and monologue_duration_ms > 3000.0:
            scaling = min(1.0 + (monologue_duration_ms - 3000.0) / 4000.0, 2.0)
            effective_prob = min(self.prob * scaling, 0.85)

        if self._rng.random() >= effective_prob:
            return None
        return self._rng.choice(self.tokens)

    def should_backchannel(
        self,
        monologue_duration_ms: float,
        cadence_ms: float = 4000.0,
    ) -> bool:
        """Check whether a micro-continuer should fire during an ongoing monologue."""
        if monologue_duration_ms < 2500.0 or self.prob <= 0.0:
            return False
        return self._rng.random() < self.prob

    def schedule_backchannel(
        self,
        utterance_duration_ms: float,
        min_offset_ms: float = 1200.0,
    ) -> float | None:
        """Schedule the playout offset (in ms) for a micro-continuer acknowledgment.

        Returns offset in ms from utterance onset, or None if no continuer fires.
        Never places acknowledgment at the very beginning or end of utterance
        to prevent accidental barge-in or floor collision.
        """
        if utterance_duration_ms < 2500.0 or self._rng.random() >= self.prob:
            return None
        latest_offset = max(min_offset_ms + 100.0, utterance_duration_ms - 600.0)
        return self._rng.uniform(min_offset_ms, latest_offset)
