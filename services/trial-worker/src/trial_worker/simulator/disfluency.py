"""Seeded text-level humanization applied BEFORE TTS (D-DISFLUENCY, plan §2 W3).

Real callers do not deliver one polished utterance per turn: they prefix
requests with fillers, false-start and restart words, and hesitate at clause
boundaries. ``humanize`` injects a light dose of exactly that into the brain's
reply text before it is spoken — deterministic given the RNG state (per
trial_seed x turn_index), so trials stay replayable.

Protected tokens are never altered inside or used as false-start material:
digit runs, alphanumeric entity-like codes (letters+digits mixed), and
yes/no decision words (a corrupted "yes"/"no" would flip §8 gate outcomes).

Intensity scales all probabilities linearly; ``intensity=0`` disables
humanization entirely and short texts pass through untouched.

Acoustic-cue mode (B3/B4, ``acoustic_cues=True``): instead of clean-text
tokens, fillers render as REDUCED delivery cues — lowercase "um…" / "uh…"
with a trailing ellipsis TTS voices as a soft trailing sound — sentence ends
soften to "…" on ~15% of sentences, and paragraph breaks ("\n\n") mark longer
clause-boundary pauses that TTS renders as real silence. "(pause)"-style
literal markers are deliberately never emitted: they would be read aloud.
"""

from __future__ import annotations

import random
import re

#: Turn-initial filler prefixes (~8% of turns at intensity 1.0).
FILLER_PREFIXES: tuple[str, ...] = ("um,", "uh,", "look,", "so,")

#: Mid-utterance hesitation tokens inserted after clause boundaries (~6%).
HESITATIONS: tuple[str, ...] = ("um,", "uh,", "er,")

#: Reduced acoustic filler cues (B3): lowercase with trailing ellipsis, which
#: Gemini/Chirp TTS voice as a soft trailing sound rather than a clean word.
ACOUSTIC_FILLERS: tuple[str, ...] = ("um…", "uh…")

_PROB_FILLER_PREFIX = 0.08
_PROB_FALSE_START = 0.05
_PROB_HESITATION = 0.06

#: Sentences whose final period softens to an ellipsis (B3) at intensity 1.0.
_PROB_TRAILING_ELLIPSIS = 0.15

#: Clause boundaries turned into a paragraph-break pause (B4) at intensity 1.0.
_PROB_PAUSE_BREAK = 0.10

#: Texts shorter than this pass through untouched.
_MIN_WORDS = 5

_WORD_RE = re.compile(r"\S+")
_CLAUSE_BOUNDARY_RE = re.compile(r",\s")

#: A sentence ending: shortest run up to and including a period.
_SENTENCE_RE = re.compile(r"[^.]*\.")

_STRIP_CHARS = ".,!?;:\"'()"
_YES_NO_WORDS = frozenset(
    {
        "yes",
        "no",
        "yeah",
        "nah",
        "nope",
        "yep",
        "sure",
        "ok",
        "okay",
        "right",
    }
)


def _core(token: str) -> str:
    return token.strip(_STRIP_CHARS)


def _is_protected(token: str) -> bool:
    """True for tokens whose characters must survive verbatim.

    Digit runs (amounts, times), alphanumeric entity-like codes of 2+ chars
    mixing letters and digits (confirmation codes), and yes/no decision words.
    """
    core = _core(token)
    if not core:
        return True
    if core.lower() in _YES_NO_WORDS:
        return True
    has_digit = any(ch.isdigit() for ch in core)
    if has_digit:
        return True  # digit run (also covers letters+digits mixes)
    return False


def _false_start_candidate(token: str) -> bool:
    """A word safe to repeat once as a false start."""
    core = _core(token)
    if len(core) < 2 or not core.isalpha():
        return False
    return not _is_protected(token)


def _soften_sentence_ends(text: str, rng: random.Random, prob: float) -> str:
    """Soften sentence-final periods to "…" (B3), each sentence an independent
    ``prob`` coin. Periods that are part of a number ("3.50", "55021.") are
    never touched — digit runs must survive verbatim."""
    parts: list[str] = []
    pos = 0
    for match in _SENTENCE_RE.finditer(text):
        parts.append(text[pos : match.start()])
        sentence = match.group(0)
        if len(sentence) >= 2 and not sentence[-2].isdigit() and rng.random() < prob:
            sentence = f"{sentence[:-1]}…"
        parts.append(sentence)
        pos = match.end()
    parts.append(text[pos:])
    return "".join(parts)


def _insert_pause_breaks(text: str, rng: random.Random, prob: float) -> str:
    """Turn some ", " clause boundaries into paragraph breaks "\n\n" (B4) —
    TTS renders those as a real pause; left-to-right coins stay deterministic."""
    return _CLAUSE_BOUNDARY_RE.sub(
        lambda m: f"{m.group(0)[0]}\n\n" if rng.random() < prob else m.group(0),
        text,
    )


def humanize(
    text: str,
    rng: random.Random,
    *,
    intensity: float = 1.0,
    acoustic_cues: bool = False,
) -> str:
    """Return ``text`` with light natural-speech disfluencies injected.

    Draw order (all from ``rng``, so the sequence is deterministic):
      1. filler prefix on the turn,
      2. at most one false-start word repeat,
      3. at most one mid-utterance hesitation at a comma clause boundary,
      4. acoustic mode only: sentence-final "…" softening (~15% of sentences),
      5. acoustic mode only: "\n\n" pause breaks at clause boundaries.

    With ``acoustic_cues=True`` (B3/B4) fillers render as REDUCED lowercase
    cues with trailing ellipsis ("um…", "uh…") instead of clean comma tokens.
    """
    if intensity <= 0.0 or not text or not text.strip():
        return text
    if len(_WORD_RE.findall(text)) < _MIN_WORDS:
        return text

    out = text

    # 1. Filler prefix on the turn ("Um, hi, I need to change my flight").
    if rng.random() < _PROB_FILLER_PREFIX * intensity:
        if acoustic_cues:
            out = f"{rng.choice(ACOUSTIC_FILLERS)} {out}"
        else:
            filler = rng.choice(FILLER_PREFIXES)
            out = f"{filler[0].upper() + filler[1:]} {out}"

    # 2. False start: repeat one eligible word verbatim ("I need I need to ...").
    if rng.random() < _PROB_FALSE_START * intensity:
        candidates: list[tuple[int, str]] = []
        for match in _WORD_RE.finditer(out):
            token = match.group(0)
            if _false_start_candidate(token):
                candidates.append((match.start(), _core(token)))
        if candidates:
            pos, word = rng.choice(candidates)
            out = f"{out[:pos]}{word} {out[pos:]}"

    # 3. Hesitation at a clause boundary ("Sure, um, here is the code");
    # acoustic mode uses reduced cues instead ("Sure, um… here is the code").
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(out))
    if boundaries and rng.random() < _PROB_HESITATION * intensity:
        boundary = rng.choice(boundaries)
        if acoustic_cues:
            hesitation = rng.choice(ACOUSTIC_FILLERS)
        else:
            hesitation = rng.choice(HESITATIONS)
        pos = boundary.end()
        out = f"{out[:pos]}{hesitation} {out[pos:]}"

    if not acoustic_cues:
        return out

    # 4. Sentence-final softening: "I guess so." -> "I guess so…" (B3).
    out = _soften_sentence_ends(out, rng, _PROB_TRAILING_ELLIPSIS * intensity)

    # 5. Paragraph-break pauses at clause boundaries (B4); never literal
    # "(pause)" markers — those would be read aloud.
    out = _insert_pause_breaks(out, rng, _PROB_PAUSE_BREAK * intensity)

    return out
