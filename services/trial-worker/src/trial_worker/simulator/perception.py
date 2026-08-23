"""Caller-side perception filter: the simulated caller mishears the agent.

Realism plan §1 D-MISHEAR / W4 #3: a caller in a noisy place does not hear
the agent's words cleanly, but the bench's brain previously read a perfect
``output_transcription`` even at 0 dB SNR (finding B7). This module corrupts
the agent transcript BEFORE it reaches the simulator brain — a text-level
proxy for STT-side mishearing (explicit plan non-goal: real caller-side STT).

It affects ONLY the simulator's input text; artifacts, judges' inputs and the
emitted ``user_speech`` intent events stay untouched.

Corruption model (deterministic, pure in ``(text, seed, snr_db)``):
- inactive at ``snr_db is None or snr_db >= 15`` — clean conditions;
- below 15 dB the severity ``s = clamp((15 - snr) / 15, 0, 1)`` scales three
  word-level effects: drops (up to ~12% = 4%·s·3), digit/letter garble swaps
  at half the drop rate, and ``[unintelligible]`` word replacements
  (~4%·s·3);
- each token gets ONE uniform draw compared against the combined rate plus a
  second draw for the effect kind, so the corrupted-token set only ever GROWS
  as severity rises (strict monotonicity per token, not just in aggregate);
- never returns an empty string and stays within the input's length ballpark.
"""

from __future__ import annotations

import random

__all__ = ["PerceptionFilter"]

#: SNR threshold at/above which the caller hears everything cleanly.
PERCEPTION_ACTIVE_BELOW_SNR_DB = 15.0

#: Max word-drop rate at full severity: ~12% (= 4% · severity · 3, plan W4 #3).
_DROP_RATE_MAX = 0.12
#: Digit/letter garble swaps run at half the drop rate ("lower rate").
_GARBLE_RATE_FACTOR = 0.5
#: "[unintelligible]" replacement rate at full severity (~4% · severity · 3).
_UNINTELLIGIBLE_RATE_MAX = 0.12
_UNINTELLIGIBLE = "[unintelligible]"
_DIGITS = "0123456789"
_DIGIT_CHOICES = 10


def _severity(snr_db: float | None) -> float:
    """Corruption severity in [0, 1]; 0 when the filter is inactive."""
    if snr_db is None or snr_db >= PERCEPTION_ACTIVE_BELOW_SNR_DB:
        return 0.0
    return min(
        1.0,
        max(0.0, (PERCEPTION_ACTIVE_BELOW_SNR_DB - snr_db) / PERCEPTION_ACTIVE_BELOW_SNR_DB),
    )


def _garble_token(token: str, u_pick: float, u_new: float) -> str:
    """Deterministic single-token garble from PRE-DRAWN uniforms (fixed cost).

    Digits get swapped to a different digit; alphabetic tokens get two
    adjacent letters transposed. Consuming no RNG here keeps the draw stream
    aligned across severities (see :func:`degrade_transcript`).
    """
    if len(token) < 2:
        return token
    chars = list(token)
    digit_positions = [i for i, ch in enumerate(chars) if ch.isdigit()]
    if digit_positions:
        pos = digit_positions[int(u_pick * len(digit_positions)) % len(digit_positions)]
        old = int(chars[pos])
        chars[pos] = _DIGITS[(old + 1 + int(u_new * (_DIGIT_CHOICES - 1))) % 10]
        return "".join(chars)
    alpha_positions = [i for i, ch in enumerate(chars) if ch.isalpha()]
    if len(alpha_positions) >= 2:
        k = int(u_pick * (len(alpha_positions) - 1)) % (len(alpha_positions) - 1)
        a, b = alpha_positions[k], alpha_positions[k + 1]
        chars[a], chars[b] = chars[b], chars[a]
        return "".join(chars)
    return token


def degrade_transcript(agent_said: str, snr_db: float | None, seed: int) -> str:
    """Pure corruption function of ``(text, seed, snr_db)`` — see module docstring."""
    severity = _severity(snr_db)
    if severity <= 0.0 or not agent_said:
        return agent_said
    p_unintelligible = _UNINTELLIGIBLE_RATE_MAX * severity
    p_drop = _DROP_RATE_MAX * severity
    p_garble = _DROP_RATE_MAX * _GARBLE_RATE_FACTOR * severity
    total_rate = p_unintelligible + p_drop + p_garble
    rng = random.Random(f"mishear:{seed}:{agent_said}")
    kept: list[str] = []
    for token in agent_said.split():
        # Exactly FOUR draws per token on EVERY code path: the uniform stream
        # is therefore identical across severities, and because all three
        # effect rates scale linearly with severity, a token corrupted at one
        # severity stays corrupted at every higher one (strict monotonicity).
        u_total = rng.random()
        u_kind = rng.random()
        u_pick = rng.random()
        u_new = rng.random()
        if u_total >= total_rate:
            kept.append(token)
            continue
        kind = u_kind / total_rate
        if kind < p_unintelligible / total_rate:
            kept.append(_UNINTELLIGIBLE)
        elif kind < (p_unintelligible + p_drop) / total_rate:
            continue  # dropped word: the caller never heard it
        else:
            kept.append(_garble_token(token, u_pick, u_new))
    degraded = " ".join(kept)
    if not degraded.strip():
        # Never hand the brain an empty utterance.
        return agent_said
    return degraded


class PerceptionFilter:
    """Per-trial handle around :func:`degrade_transcript`.

    Built ONCE per ``TrialWorker.run`` and applied to every agent→brain
    transcript handoff when ``spec.caller_mishears`` is set.
    """

    def __init__(self, snr_db: float | None, seed: int) -> None:
        self.snr_db = snr_db
        self.seed = seed

    @property
    def active(self) -> bool:
        """True when the noise condition is strong enough to corrupt speech."""
        return _severity(self.snr_db) > 0.0

    def degrade(self, agent_said: str) -> str:
        """Return what the simulated caller actually heard."""
        return degrade_transcript(agent_said, self.snr_db, self.seed)
