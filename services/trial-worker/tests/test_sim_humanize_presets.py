"""Tests for B3/B4 acoustic-cue humanization + G2 persona-behavior presets."""

from __future__ import annotations

import random
import re

import pytest
from eval_schemas import Persona
from trial_worker.simulator.disfluency import ACOUSTIC_FILLERS, humanize
from trial_worker.tts.registry import PERSONA_BEHAVIOR_PRESETS, VoiceRegistry

# ------------------------------------------- B3/B4 acoustic-cue humanize

_CUE_TOKENS = set(ACOUSTIC_FILLERS)  # {"um…", "uh…"} — reduced lowercase cues


def test_acoustic_fillers_render_as_reduced_lowercase_cues() -> None:
    """B3: fillers come out REDUCED ("um…", "uh…" lowercase + ellipsis), never
    as the clean comma tokens."""
    plain = "I really need to change my flight today please"

    fired_prefix_seeds = []
    for seed in range(800):
        out = humanize(plain, random.Random(seed), acoustic_cues=True)
        first = out.split()[0]
        if first.lower() in {"um", "uh"} or first.startswith(("um…", "uh…")):
            fired_prefix_seeds.append((seed, first))

    assert fired_prefix_seeds  # the prefix branch actually fires
    for _, first in fired_prefix_seeds:
        assert first in _CUE_TOKENS  # lowercase reduced form, trailing "…"

    comma_text = "Yes sure, here is the reference number okay thanks"
    hes_pattern = rf", ({'|'.join(_CUE_TOKENS)}|um|uh) "
    fired: list[tuple[int, str]] = []
    for seed in range(3000):
        out = humanize(comma_text, random.Random(seed), acoustic_cues=True)
        match = re.search(hes_pattern, out)
        if match is not None:
            fired.append((seed, match.group(1)))
    assert fired  # hesitation branch fires too
    for _, token in fired[:20]:
        assert token in _CUE_TOKENS
    # No clean-text filler tokens survive into acoustic mode.
    for seed in range(300):
        out = humanize(comma_text, random.Random(seed), acoustic_cues=True)
        assert not re.search(r"\b[Uu]m,|\b[Uu]h,|\b[Ee]r,", out)


def test_sentence_final_ellipsis_softening_rate() -> None:
    """B3: ~15% of sentences get a final-period -> "…" softening."""
    single = "I guess that works for me today."
    n = 2000
    hits = sum(
        humanize(single, random.Random(s), acoustic_cues=True).endswith("…") for s in range(n)
    )
    assert 0.09 <= hits / n <= 0.22

    multi = "Sure thing. I will check it now. Please hold on."
    softened_counts = [
        humanize(multi, random.Random(s), acoustic_cues=True).count("…") for s in range(400)
    ]
    assert all(0 <= c <= 3 for c in softened_counts)
    assert sum(c > 0 for c in softened_counts) > 40  # softening actually occurs


def test_sentence_softening_never_corrupts_numbers() -> None:
    """Digit-adjacent periods stay periods: amounts and codes survive verbatim."""
    text = "my total is 3.50 dollars so please confirm order 55021. thanks"
    for seed in range(400):
        out = humanize(text, random.Random(seed), intensity=4.0, acoustic_cues=True)
        assert "3.50" in out
        assert re.search(r"\d…", out) is None  # no ellipsis glued to a digit


def test_pause_breaks_inserted_at_clause_boundaries_scaled_by_intensity() -> None:
    """B4: paragraph breaks mark longer pauses; rate scales with intensity;
    literal "(pause)" markers are never emitted."""
    text = "So look, I want the morning slot, not the evening one, thanks"

    def breaks(intensity: float, n: int = 600) -> int:
        return sum(
            "\n\n" in humanize(text, random.Random(s), intensity=intensity, acoustic_cues=True)
            for s in range(n)
        )

    low, high = breaks(0.5), breaks(3.0)
    assert low > 10  # the pause branch actually fires
    assert high > low * 2  # intensity scales how often pauses appear
    for seed in range(300):
        out = humanize(text, random.Random(seed), acoustic_cues=True)
        assert "(pause)" not in out
        assert "(long pause)" not in out
        if "\n\n" in out:
            # Breaks only replace comma-space boundaries, nothing else.
            assert out.replace(",\n\n", "").count("\n\n") == 0


def test_acoustic_mode_deterministic_and_distinct_from_clean() -> None:
    text = "So I want to move my booking to Friday morning, if possible"
    for seed in (11, 23, 97):
        a = humanize(text, random.Random(seed), acoustic_cues=True)
        b = humanize(text, random.Random(seed), acoustic_cues=True)
        assert a == b  # same rng state => identical rendering

    # Same seed, different mode: the renderings genuinely diverge somewhere.
    assert any(
        humanize(text, random.Random(s)) != humanize(text, random.Random(s), acoustic_cues=True)
        for s in range(400)
    )


def test_default_path_byte_identical_to_legacy_behavior() -> None:
    """acoustic_cues defaults False: results equal the legacy call exactly."""
    texts = (
        "So I want to move my booking to Friday morning please",
        "yes my code AB12CD34 is tied to order 55021 so confirm it",
    )
    for text in texts:
        for seed in range(100):
            rng = random.Random(seed)
            legacy = humanize(text, rng)
            rng = random.Random(seed)
            assert humanize(text, rng, acoustic_cues=False) == legacy


def test_acoustic_mode_keeps_protected_tokens() -> None:
    """Protection rules unchanged in cue mode (digits/codes/yes-no words)."""
    text = "yes my code AB12CD34 is tied to order 55021 so please confirm it now"
    for seed in range(300):
        out = humanize(text, random.Random(seed), intensity=3.0, acoustic_cues=True)
        assert "AB12CD34" in out
        assert "55021" in out
        assert re.search(r"\byes\b", out)


# ------------------------------------------------ G2 persona-behavior presets


def test_persona_behavior_presets_exact_contract() -> None:
    """The exported mapping WIRE consumes — exact keys and values."""
    assert PERSONA_BEHAVIOR_PRESETS == {
        "aggressive-impatient": {"gap_range_ms": (80, 200)},
        "elderly-slow": {"gap_range_ms": (900, 2200), "think_bias": True},
        "forgetful-disorganized": {"disfluency_intensity": 2.0},
    }


@pytest.mark.parametrize(
    ("persona_id", "profile_name", "voice"),
    [
        ("aggressive-impatient", "aggressive-impatient", "Fenrir"),
        ("scenario-2-aggressive-impatient-v3", "aggressive-impatient", "Fenrir"),
        ("elderly-slow", "elderly-slow", "Charon"),
        ("p9-elderly-slow", "elderly-slow", "Charon"),
        ("forgetful-disorganized", "forgetful-disorganized", "Puck"),
    ],
)
def test_for_persona_preset_substring_maps_to_coupled_voice(
    persona_id: str, profile_name: str, voice: str
) -> None:
    profile = VoiceRegistry().for_persona(Persona(persona_id=persona_id))
    assert profile.name == profile_name
    assert profile.voice_name == voice
    assert profile.provider == "gemini_tts"
    assert profile.style_prompt  # coupled delivery style always present


def test_coupled_styles_match_their_behavior() -> None:
    registry = VoiceRegistry()
    aggressive = registry.get("aggressive-impatient").style_prompt or ""
    assert "clipped" in aggressive and "frustrated" in aggressive
    elderly = registry.get("elderly-slow").style_prompt or ""
    assert "slow" in elderly or "deliberate" in elderly
    forgetful = registry.get("forgetful-disorganized").style_prompt or ""
    assert "scattered" in forgetful or "unsure" in forgetful


def test_for_persona_preset_precedence() -> None:
    """Explicit tts_style_prompt > persona-id preset > patience rule."""
    registry = VoiceRegistry()

    # Explicit style prompt wins even when the id names a preset.
    styled = registry.for_persona(
        Persona(
            persona_id="elderly-slow",
            tts_style_prompt="Speak like a whispering caller in a library",
        )
    )
    assert styled.name == "persona-elderly-slow"
    assert styled.style_prompt == "Speak like a whispering caller in a library"

    # Preset id wins over the plain patience="impatient" rule.
    both = registry.for_persona(Persona(persona_id="aggressive-impatient", patience="impatient"))
    assert both.name == "aggressive-impatient"

    # Plain impatient personas keep the legacy mapping.
    plain = registry.for_persona(Persona(persona_id="p2", patience="impatient"))
    assert plain.name == "impatient"


# ----------------------------------------------- New Phase 1 Disfluency tests


def test_self_repair_with_em_dashes_and_editing_terms() -> None:
    """Realistic self-repairs with em-dashes and editing terms (e.g. 'Den— uh, Denver')."""
    text = "I need to travel to Denver tomorrow morning please"
    repairs_found: list[str] = []
    for seed in range(500):
        out = humanize(text, random.Random(seed), intensity=2.0)
        if "—" in out:
            repairs_found.append(out)

    assert len(repairs_found) > 10
    # Verify structure: prefix + em-dash + editing term + full word
    repair_pattern = re.compile(r"\b[A-Za-z]+—\s*(?:uh,|um,|I mean,|actually,|sorry,)\s*[A-Za-z]+")
    assert any(repair_pattern.search(r) for r in repairs_found)


def test_cognitive_load_pre_entity_hesitation() -> None:
    """Cognitive load from codes/digit runs prompts pre-entity hesitations."""
    from trial_worker.simulator.state import AffectiveState

    text = "My confirmation code is XK7Q2P and my pin is 48291 thanks"
    hesitations: list[str] = []
    confused_state = AffectiveState(confusion=0.8, frustration=0.5)

    for seed in range(500):
        out = humanize(
            text,
            random.Random(seed),
            intensity=1.5,
            affective_state=confused_state,
        )
        if re.search(r"(?:um,|uh,|er,)\s*XK7Q2P", out) or re.search(r"(?:um,|uh,|er,)\s*48291", out):
            hesitations.append(out)

    assert len(hesitations) > 5
    # Critical invariant: the protected entities themselves must remain intact
    for h in hesitations:
        assert "XK7Q2P" in h
        assert "48291" in h


def test_acoustic_phonation_tags_triggered_by_affective_state() -> None:
    """Acoustic phonation tags [sighs], [inhale], [clears throat] fired by affective state."""
    from trial_worker.simulator.state import AffectiveState

    text = "I have already told you my account number three times"
    frustrated = AffectiveState(frustration=0.9)
    hurried = AffectiveState(hurriedness=0.9)
    confused = AffectiveState(confusion=0.9)

    sighs_count = sum(
        "[sighs]" in humanize(text, random.Random(s), acoustic_cues=True, affective_state=frustrated)
        for s in range(300)
    )
    assert sighs_count > 15

    inhale_count = sum(
        "[inhale]" in humanize(text, random.Random(s), acoustic_cues=True, affective_state=hurried)
        for s in range(300)
    )
    assert inhale_count > 15

    throat_count = sum(
        "[clears throat]" in humanize(text, random.Random(s), acoustic_cues=True, affective_state=confused)
        for s in range(300)
    )
    assert throat_count > 15


def test_contrastive_stress_capitalization_under_frustration() -> None:
    """Frustration triggers emphatic capitalized contrast words (e.g. MORNING, NOT, ALREADY)."""
    from trial_worker.simulator.state import AffectiveState

    text = "I need the morning flight, not the evening one please"
    frustrated = AffectiveState(frustration=0.8)

    stressed_found = []
    for seed in range(300):
        out = humanize(text, random.Random(seed), affective_state=frustrated)
        if "MORNING" in out or "NOT" in out or "EVENING" in out:
            stressed_found.append(out)

    assert len(stressed_found) > 10

