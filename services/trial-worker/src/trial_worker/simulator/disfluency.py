"""Seeded text-level humanization applied BEFORE TTS (D-DISFLUENCY, plan §2 W3).

Real callers do not deliver one polished utterance per turn: they prefix
requests with fillers, false-start and restart words, hesitate at clause
boundaries, and make self-repairs. ``humanize`` injects a calibrated dose of
these disfluencies into the brain's reply text before it is spoken —
deterministic given the RNG state (per trial_seed x turn_index), so trials
stay replayable.

Protected tokens are never altered inside or used as false-start material:
digit runs, alphanumeric entity-like codes (letters+digits mixed), and
yes/no decision words (a corrupted "yes"/"no" would flip §8 gate outcomes).

Cognitive load scaling: utterances containing complex digit runs, dates, and
alphanumeric codes, or generated under confused/frustrated affective states,
experience higher filler and hesitation density, including pre-entity
retrieval hesitations.

Self-repairs: realistic conversational restarts with em-dashes and editing
terms (e.g. "Den— uh, Denver", "Fri— actually, Friday").

Acoustic-cue mode (B3/B4, ``acoustic_cues=True``): instead of clean-text
tokens, fillers render as REDUCED delivery cues — lowercase "um…" / "uh…"
with a trailing ellipsis TTS voices as a soft trailing sound — sentence ends
soften to "…" on ~15% of sentences, and paragraph breaks ("\n\n") mark longer
clause-boundary pauses that TTS renders as real silence. Explicit acoustic
phonation tags (e.g. "[sighs]", "[inhale]", "[clears throat]") and
contrastive stress are emitted when affective state or cue mode warrants.
"""

from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trial_worker.simulator.state import AffectiveState

#: Turn-initial filler prefixes (~8% of turns at intensity 1.0).
FILLER_PREFIXES: tuple[str, ...] = ("um,", "uh,", "look,", "so,")

#: Mid-utterance hesitation tokens inserted after clause boundaries (~6%).
HESITATIONS: tuple[str, ...] = ("um,", "uh,", "er,")

#: Reduced acoustic filler cues (B3): lowercase with trailing ellipsis, which
#: Gemini/Chirp TTS voice as a soft trailing sound rather than a clean word.
ACOUSTIC_FILLERS: tuple[str, ...] = ("um…", "uh…")

#: Realistic self-repair editing terms.
EDITING_TERMS_CLEAN: tuple[str, ...] = ("uh,", "um,", "I mean,", "actually,", "sorry,")
EDITING_TERMS_ACOUSTIC: tuple[str, ...] = ("uh…", "um…", "I mean…", "actually…", "sorry…")

#: Acoustic tags for TTS phonation.
TAG_SIGHS = "[sighs]"
TAG_INHALE = "[inhale]"
TAG_CLEARS_THROAT = "[clears throat]"

_PROB_FILLER_PREFIX = 0.08
_PROB_FALSE_START = 0.05
_PROB_SELF_REPAIR = 0.06
_PROB_HESITATION = 0.06
_PROB_PRE_ENTITY_HESITATION = 0.15

#: Sentences whose final period softens to an ellipsis (B3) at intensity 1.0.
_PROB_TRAILING_ELLIPSIS = 0.15

#: Clause boundaries turned into a paragraph-break pause (B4) at intensity 1.0.
_PROB_PAUSE_BREAK = 0.10

#: Texts shorter than this pass through untouched.
_MIN_WORDS = 5

_WORD_RE = re.compile(r"\S+")
_CLAUSE_BOUNDARY_RE = re.compile(r",\s")
_HIGH_LOAD_ENTITY_RE = re.compile(r"\b([A-Za-z0-9]*\d+[A-Za-z0-9]*|\d{3,})\b")

#: Contrastive words eligible for emphatic stress under frustration/urgency.
_CONTRASTIVE_WORDS = frozenset(
    {
        "not",
        "today",
        "morning",
        "evening",
        "first",
        "wrong",
        "right",
        "already",
        "now",
        "cancel",
        "change",
        "instead",
        "only",
        "never",
    }
)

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


def _self_repair_candidate(token: str) -> bool:
    """A word safe to cut and repair with an em-dash and editing term."""
    core = _core(token)
    if len(core) < 3 or not core.isalpha():
        return False
    return not _is_protected(token)


def _calculate_cognitive_load(
    text: str,
    affective_state: AffectiveState | None,
) -> float:
    """Compute cognitive load multiplier from text entities and affective dimensions."""
    load = 1.0
    # Entity complexity in text (digit runs, codes, dates)
    entity_matches = len(_HIGH_LOAD_ENTITY_RE.findall(text))
    if entity_matches > 0:
        load += min(0.6, entity_matches * 0.2)

    if affective_state is not None:
        # Confusion and frustration heighten cognitive load and disfluency
        load += affective_state.confusion * 0.8 + affective_state.frustration * 0.4
    return load


def _inject_pre_entity_hesitation(
    text: str,
    rng: random.Random,
    prob: float,
    acoustic_cues: bool,
) -> str:
    """Hesitate briefly before complex numbers/codes as cognitive retrieval pause."""
    if rng.random() >= prob:
        return text
    matches = list(_HIGH_LOAD_ENTITY_RE.finditer(text))
    if not matches:
        return text
    target = rng.choice(matches)
    pos = target.start()
    if pos > 0 and text[pos - 1] in " \t,":
        hesitation = rng.choice(ACOUSTIC_FILLERS if acoustic_cues else HESITATIONS)
        prefix = text[:pos]
        if prefix.endswith(", "):
            return f"{prefix}{hesitation} {text[pos:]}"
        elif prefix.endswith(" "):
            return f"{prefix}{hesitation} {text[pos:]}"
        else:
            return f"{prefix} {hesitation} {text[pos:]}"
    return text


def _inject_self_repair(
    text: str,
    rng: random.Random,
    prob: float,
    acoustic_cues: bool,
) -> str:
    """Inject realistic em-dash self-repair ("Den— uh, Denver")."""
    if rng.random() >= prob:
        return text
    candidates: list[tuple[int, int, str]] = []
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        if _self_repair_candidate(token):
            candidates.append((match.start(), match.end(), token))
    if not candidates:
        return text
    start, end, token = rng.choice(candidates)
    core = _core(token)
    cut_len = min(len(core) - 1, max(2, len(core) // 2))
    prefix = core[:cut_len]
    editing_term = rng.choice(EDITING_TERMS_ACOUSTIC if acoustic_cues else EDITING_TERMS_CLEAN)
    if core[0].isupper() and prefix:
        prefix = prefix[0].upper() + prefix[1:]
    repaired = f"{prefix}— {editing_term} {token}"
    return f"{text[:start]}{repaired}{text[end:]}"


def _inject_acoustic_tags(
    text: str,
    rng: random.Random,
    affective_state: AffectiveState | None,
) -> str:
    """Add acoustic phonation tags ([sighs], [inhale], [clears throat])."""
    if affective_state is None:
        return text
    out = text
    # Frustration -> sigh
    if affective_state.frustration >= 0.3 and rng.random() < 0.5 * affective_state.frustration:
        if TAG_SIGHS not in out:
            out = f"{TAG_SIGHS} {out}"
    # Hurriedness -> sharp inhale
    elif affective_state.hurriedness >= 0.3 and rng.random() < 0.5 * affective_state.hurriedness:
        if TAG_INHALE not in out:
            out = f"{TAG_INHALE} {out}"
    # Confusion -> throat clearing
    elif affective_state.confusion >= 0.3 and rng.random() < 0.5 * affective_state.confusion:
        if TAG_CLEARS_THROAT not in out:
            out = f"{TAG_CLEARS_THROAT} {out}"
    return out


def _apply_contrastive_stress(
    text: str,
    rng: random.Random,
    affective_state: AffectiveState | None,
) -> str:
    """Capitalize key contrastive words for emphatic acoustic stress."""
    if affective_state is None:
        return text
    # Emphasize under heightened frustration or urgency
    stress_prob = 0.35 * max(affective_state.frustration, affective_state.hurriedness)
    if stress_prob < 0.10 or rng.random() >= stress_prob:
        return text

    candidates: list[tuple[int, int, str]] = []
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        core = _core(token).lower()
        if core in _CONTRASTIVE_WORDS and not _core(token).isupper():
            candidates.append((match.start(), match.end(), token))
    if not candidates:
        return text
    start, end, token = rng.choice(candidates)
    stressed = token.upper()
    return f"{text[:start]}{stressed}{text[end:]}"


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
    affective_state: AffectiveState | None = None,
) -> str:
    """Return ``text`` with calibrated natural-speech disfluencies injected.

    Draw order (all from ``rng``, so the sequence is deterministic):
      1. acoustic mode only: acoustic phonation tags ([sighs], [inhale], etc.),
      2. filler prefix on the turn,
      3. cognitive pre-entity hesitation before complex codes/numbers,
      4. false start or em-dash self-repair ("Den— uh, Denver"),
      5. mid-utterance hesitation at a comma clause boundary,
      6. contrastive stress capitalization under frustration/hurriedness,
      7. acoustic mode only: sentence-final "…" softening (~15% of sentences),
      8. acoustic mode only: "\n\n" pause breaks at clause boundaries.

    With ``acoustic_cues=True`` (B3/B4) fillers render as REDUCED lowercase
    cues with trailing ellipsis ("um…", "uh…") instead of clean comma tokens.
    """
    if intensity <= 0.0 or not text or not text.strip():
        return text
    if len(_WORD_RE.findall(text)) < _MIN_WORDS:
        return text

    cognitive_load = _calculate_cognitive_load(text, affective_state)
    effective_intensity = intensity * cognitive_load

    out = text

    # 1. Acoustic tags (acoustic mode only or with affective state)
    if acoustic_cues:
        out = _inject_acoustic_tags(out, rng, affective_state)

    # 2. Filler prefix on the turn ("Um, hi, I need to change my flight").
    if rng.random() < _PROB_FILLER_PREFIX * effective_intensity:
        if acoustic_cues:
            out = f"{rng.choice(ACOUSTIC_FILLERS)} {out}"
        else:
            filler = rng.choice(FILLER_PREFIXES)
            out = f"{filler[0].upper() + filler[1:]} {out}"

    # 3. Pre-entity / high-cognitive-load retrieval hesitation
    out = _inject_pre_entity_hesitation(
        out, rng, _PROB_PRE_ENTITY_HESITATION * (cognitive_load - 0.7), acoustic_cues
    )

    # 4. Self-repair with em-dash OR False start word repeat
    repair_coin = rng.random()
    if repair_coin < _PROB_SELF_REPAIR * effective_intensity:
        out = _inject_self_repair(out, rng, 1.0, acoustic_cues)
    elif repair_coin < (_PROB_SELF_REPAIR + _PROB_FALSE_START) * effective_intensity:
        candidates: list[tuple[int, str]] = []
        for match in _WORD_RE.finditer(out):
            token = match.group(0)
            if _false_start_candidate(token):
                candidates.append((match.start(), _core(token)))
        if candidates:
            pos, word = rng.choice(candidates)
            out = f"{out[:pos]}{word} {out[pos:]}"

    # 5. Hesitation at a clause boundary ("Sure, um, here is the code");
    # acoustic mode uses reduced cues instead ("Sure, um… here is the code").
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(out))
    if boundaries and rng.random() < _PROB_HESITATION * effective_intensity:
        boundary = rng.choice(boundaries)
        if acoustic_cues:
            hesitation = rng.choice(ACOUSTIC_FILLERS)
        else:
            hesitation = rng.choice(HESITATIONS)
        pos = boundary.end()
        out = f"{out[:pos]}{hesitation} {out[pos:]}"

    # 6. Contrastive stress
    if acoustic_cues or affective_state is not None:
        out = _apply_contrastive_stress(out, rng, affective_state)

    if not acoustic_cues:
        return out

    # 7. Sentence-final softening: "I guess so." -> "I guess so…" (B3).
    out = _soften_sentence_ends(out, rng, _PROB_TRAILING_ELLIPSIS * effective_intensity)

    # 8. Paragraph-break pauses at clause boundaries (B4); never literal
    # "(pause)" markers — those would be read aloud.
    out = _insert_pause_breaks(out, rng, _PROB_PAUSE_BREAK * effective_intensity)

    return out
