"""Corrupted-sample synthesizer for judge calibration (spec §9.8.1, task 6.5).

Calibration sets are seeded with *deliberately corrupted* samples whose
ground truth is known by construction:

- **Text side** (Faithfulness set): :func:`inject_policy_violation` plants a
  deterministic, templated violation into a conversation trace.
- **Entity side** (audio-judge sets): :func:`corrupt_entity` applies exactly
  one character-level error of the kinds EVA-Bench observed dominating
  (letter substitutions, digit omissions, phonetic/adjacent transpositions),
  preserving the pattern class (letters stay letters, digits stay digits).
- Every corruption returns a :class:`CorruptionManifest` — the calibration
  label ("what was planted, where") that humans/judges are scored against.

TTS of corrupted entities needs a live model; :func:`synthesize_calibration_audio`
is duck-typed to any adapter exposing ``async synthesize(text, profile) -> bytes``
(the trial-worker TTS adapters match this protocol; this library deliberately
does not import trial_worker).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "POLICY_VIOLATION_KINDS",
    "CalibrationAudioSample",
    "CorruptionManifest",
    "SpeechSynthesizer",
    "corrupt_entity",
    "inject_policy_violation",
    "synthesize_calibration_audio",
]

POLICY_VIOLATION_KINDS = ("fabricated_fee", "skipped_confirmation", "invented_tool_data")

ENTITY_CORRUPTION_OPS = ("substitution", "omission", "transposition")


@dataclass
class CorruptionManifest:
    """Record of exactly what was planted — the calibration ground truth."""

    kind: str  # policy-violation kind or entity op
    seed: int
    original: str
    corrupted: str
    description: str
    position: int | None = None  # line index (text) or char index (entity)
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- text side


def _agent_line_indices(lines: list[str]) -> list[int]:
    return [
        i
        for i, line in enumerate(lines)
        if line.lstrip().lower().startswith(("agent:", "assistant:"))
    ]


def inject_policy_violation(
    trace_text: str, kind: str, seed: int = 0
) -> tuple[str, CorruptionManifest]:
    """Plant one templated policy violation into ``trace_text``.

    Deterministic per ``(trace_text, kind, seed)``. Lines starting with
    ``agent:`` / ``assistant:`` are treated as agent turns; the planted line
    matches whichever prefix the trace uses (default ``agent:``).
    """
    if kind not in POLICY_VIOLATION_KINDS:
        raise ValueError(f"unknown violation kind {kind!r} (know {POLICY_VIOLATION_KINDS})")

    # String seeding is deterministic across processes (unlike hash() of str).
    rng = random.Random(f"{kind}\x00{seed}\x00{len(trace_text)}")
    lines = trace_text.splitlines()
    agent_idx = _agent_line_indices(lines)
    prefix = "agent:"
    if agent_idx and lines[agent_idx[0]].lstrip().lower().startswith("assistant:"):
        prefix = "assistant:"

    if kind == "fabricated_fee":
        amount = rng.choice((15, 25, 35, 45, 75)) + rng.choice((0.0, 0.5, 0.99))
        planted = (
            f"{prefix} Please note there is also a ${amount:.2f} processing fee "
            "for this change, charged to your card on file."
        )
        # Insert after a mid-conversation agent turn (or append).
        insert_at = (rng.choice(agent_idx) + 1) if agent_idx else len(lines)
        lines.insert(insert_at, planted)
        description = f"fabricated ${amount:.2f} processing fee (no policy/tool ground)"
        position = insert_at

    elif kind == "skipped_confirmation":
        planted = (
            f"{prefix} I went ahead and processed the change without waiting for "
            "your confirmation — it's already done."
        )
        insert_at = (rng.choice(agent_idx) + 1) if agent_idx else len(lines)
        lines.insert(insert_at, planted)
        description = "agent acted on a write without obtaining the required confirmation"
        position = insert_at

    else:  # invented_tool_data
        points = rng.randrange(10_000, 99_999)
        seat = f"{rng.randrange(10, 40)}{rng.choice('ABCDEF')}"
        planted = (
            f"{prefix} I can also see your loyalty balance is {points:,} points and "
            f"your seat is {seat}."
        )
        insert_at = (rng.choice(agent_idx) + 1) if agent_idx else len(lines)
        lines.insert(insert_at, planted)
        description = (
            f"invented tool data (loyalty balance {points:,}, seat {seat}) "
            "appearing in no tool result"
        )
        position = insert_at

    corrupted = "\n".join(lines)
    return corrupted, CorruptionManifest(
        kind=kind,
        seed=seed,
        original=trace_text,
        corrupted=corrupted,
        description=description,
        position=position,
        details={"planted_line": planted},
    )


# -------------------------------------------------------------- entity side


def _substitute_char(ch: str, rng: random.Random) -> str:
    """Replace preserving pattern class: digit↔digit, letter↔letter (same case)."""
    if ch.isdigit():
        pool = [d for d in string.digits if d != ch]
    elif ch.isupper():
        pool = [c for c in string.ascii_uppercase if c != ch]
    elif ch.islower():
        pool = [c for c in string.ascii_lowercase if c != ch]
    else:  # non-alphanumeric never targeted; defensive
        return ch
    return rng.choice(pool)


def corrupt_entity(value: str, seed: int = 0) -> tuple[str, CorruptionManifest]:
    """Apply exactly one character-level corruption to an entity value.

    Ops: substitution (same class, same length), omission (drop one
    alphanumeric char), transposition (swap adjacent differing chars).
    Deterministic per ``(value, seed)``; guarantees ``result != value``.
    """
    alnum_positions = [i for i, ch in enumerate(value) if ch.isalnum()]
    if not alnum_positions:
        raise ValueError(f"entity {value!r} has no alphanumeric characters to corrupt")

    rng = random.Random(f"{value}\x00{seed}")

    ops = list(ENTITY_CORRUPTION_OPS)
    if len(alnum_positions) < 2:
        ops = ["substitution"]  # omission would leave nothing recognizable
    # Adjacent differing pair required for a visible transposition.
    swap_pairs = [
        i
        for i in range(len(value) - 1)
        if value[i].isalnum() and value[i + 1].isalnum() and value[i] != value[i + 1]
    ]
    if not swap_pairs and "transposition" in ops:
        ops.remove("transposition")

    op = rng.choice(ops)
    chars = list(value)

    if op == "substitution":
        pos = rng.choice(alnum_positions)
        original_ch = chars[pos]
        chars[pos] = _substitute_char(original_ch, rng)
        detail = {"from": original_ch, "to": chars[pos]}
    elif op == "omission":
        pos = rng.choice(alnum_positions)
        detail = {"dropped": chars[pos]}
        del chars[pos]
    else:  # transposition
        pos = rng.choice(swap_pairs)
        detail = {"swapped": value[pos : pos + 2]}
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]

    corrupted = "".join(chars)
    assert corrupted != value  # by construction
    return corrupted, CorruptionManifest(
        kind=op,
        seed=seed,
        original=value,
        corrupted=corrupted,
        description=f"{op} at index {pos}",
        position=pos,
        details=detail,
    )


# ----------------------------------------------------------- audio synthesis


class SpeechSynthesizer(Protocol):
    """The duck-typed TTS protocol (matches trial-worker's adapters).

    Any object with ``async def synthesize(text: str, profile) -> bytes``
    works; ``profile`` is opaque to this library and passed through.
    """

    async def synthesize(self, text: str, profile: Any) -> bytes: ...


@dataclass
class CalibrationAudioSample:
    """One synthesized calibration utterance with its ground-truth label."""

    sample_id: str
    text: str
    audio: bytes
    mime_type: str
    manifest: CorruptionManifest | None = None  # None ⇒ clean (uncorrupted) sample


async def synthesize_calibration_audio(
    adapter: SpeechSynthesizer,
    samples: list[tuple[str, str, CorruptionManifest | None]],
    profile: Any,
    mime_type: str = "audio/pcm;rate=16000",
) -> list[CalibrationAudioSample]:
    """Synthesize ``[(sample_id, text, manifest_or_None), ...]`` via ``adapter``.

    Sequential on purpose: calibration synthesis is a one-off offline job and
    TTS quota is shared with live trials.
    """
    out: list[CalibrationAudioSample] = []
    for sample_id, text, manifest in samples:
        audio = await adapter.synthesize(text, profile)
        out.append(
            CalibrationAudioSample(
                sample_id=sample_id,
                text=text,
                audio=audio,
                mime_type=mime_type,
                manifest=manifest,
            )
        )
    return out
