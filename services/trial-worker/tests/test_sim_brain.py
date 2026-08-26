"""Unit tests for the simulator brain (task 4.1). No network: scripted fake client."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

import pytest
from eval_schemas.scenario import DecisionNode, EntitySpec, Persona, Scenario
from trial_worker.simulator import SimulatorBrain
from trial_worker.simulator.brain import END_CALL_DECLARATION, _tts_safe_entity
from trial_worker.simulator.disfluency import FILLER_PREFIXES, HESITATIONS, humanize

# ------------------------------------------------------- fake genai client


@dataclass
class FakeFunctionCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakePart:
    text: str | None = None
    function_call: FakeFunctionCall | None = None


@dataclass
class FakeContent:
    parts: list[FakePart]


@dataclass
class FakeCandidate:
    content: FakeContent


@dataclass
class FakeResponse:
    candidates: list[FakeCandidate]


def text_response(text: str) -> FakeResponse:
    return FakeResponse([FakeCandidate(FakeContent([FakePart(text=text)]))])


def end_call_response(reason: str, text: str | None = None) -> FakeResponse:
    parts = []
    if text is not None:
        parts.append(FakePart(text=text))
    parts.append(FakePart(function_call=FakeFunctionCall("end_call", {"reason": reason})))
    return FakeResponse([FakeCandidate(FakeContent(parts))])


class FakeGenAIModels:
    """Scripted stand-in for ``client.aio.models``."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> FakeResponse:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self._responses.pop(0)


class _Aio:
    def __init__(self, models: FakeGenAIModels) -> None:
        self.models = models


class FakeGenAIClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.aio = _Aio(FakeGenAIModels(responses))


# ---------------------------------------------------------------- fixtures


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        scenario_id="s1",
        domain="airline",
        intent_type="single",
        user_goal="Change your flight AB1234 to the 6pm departure on the same day.",
        decision_tree=[
            DecisionNode(
                node_id="n1",
                condition="the agent offers an earlier flight with a fare increase",
                action="accept if the increase is under $200",
                children=[
                    DecisionNode(
                        node_id="n1a",
                        condition="the increase is $200 or more",
                        action="decline and keep the original booking",
                    )
                ],
            )
        ],
        persona_id="p1",
        entities=[
            EntitySpec(
                type="confirmation_code", value="XK7Q2P", spoken_style="character-by-character"
            )
        ],
    )


@pytest.fixture
def persona() -> Persona:
    return Persona(
        persona_id="p1",
        name="Dana",
        speaking_style="clipped, businesslike, slightly rushed",
        patience="impatient",
        verbosity="terse",
    )


def make_brain(responses: list[FakeResponse], scenario: Scenario, persona: Persona, **kw: Any):
    client = FakeGenAIClient(responses)
    return SimulatorBrain(client, scenario, persona, **kw), client


# ------------------------------------------------------------------- tests


def test_model_id_recorded(scenario: Scenario, persona: Persona) -> None:
    brain, _ = make_brain([], scenario, persona)
    assert brain.model_id == "gemini-3.7-flash"
    brain2, _ = make_brain([], scenario, persona, model_id="some-other-model")
    assert brain2.model_id == "some-other-model"


def test_system_prompt_contents(scenario: Scenario, persona: Persona) -> None:
    brain, _ = make_brain([], scenario, persona)
    prompt = brain.system_prompt()

    # Goal.
    assert scenario.user_goal in prompt
    # Decision tree rendered as nested numbered rules.
    assert "1. If the agent offers an earlier flight" in prompt
    assert "1.1. If the increase is $200 or more" in prompt
    # Persona speaking style + traits.
    assert "clipped, businesslike, slightly rushed" in prompt
    assert "impatient" in prompt
    # Entities.
    assert "XK7Q2P" in prompt
    # All hard rules, including explicit completion-state discipline.
    assert "beyond your stated goal" in prompt
    assert "brief goodbye" in prompt
    assert "the agent legitimately needs" in prompt
    assert "Never repeat a request the agent has already fulfilled" in prompt
    assert "as soon as the agent verbally says it will perform" in prompt
    assert "until the agent has verbally addressed every goal" in prompt
    assert "decision rules exactly at every choice point" in prompt
    assert "character-by-character" in prompt
    # The six end_call conditions.
    for reason in (
        "goal_resolved",
        "transferred",
        "no_progress",
        "agent_closed",
        "cannot_fulfill",
        "agent_error",
    ):
        assert reason in prompt
    assert "goodbye as text AND end_call in the same model response" in prompt
    assert "goodbye AND this end_call tool in the same model response" in (
        END_CALL_DECLARATION.description or ""
    )


def test_system_prompt_natural_speech_section_after_hard_rules(
    scenario: Scenario, persona: Persona
) -> None:
    """W3/B2: a natural-speech section sits AFTER the hard-rules section and
    explicitly defers to them."""
    prompt = make_brain([], scenario, persona)[0].system_prompt()

    assert "## Natural speaking style" in prompt
    hard_idx = prompt.index("## HARD RULES")
    natural_idx = prompt.index("## Natural speaking style")
    ending_idx = prompt.index("## Ending the call")
    assert hard_idx < natural_idx < ending_idx
    # Varied phrasing / sentence-length mix / fillers / prosody guidance.
    assert "Vary your phrasing" in prompt
    assert "Mix short replies with occasional longer ones" in prompt
    assert "conversational filler" in prompt
    assert "prosody" in prompt
    # Explicit deference to the metric rules.
    assert "HARD RULES" in prompt[natural_idx:]
    assert "take precedence" in prompt[natural_idx:]


def test_default_temperature_is_0_7(scenario: Scenario, persona: Persona) -> None:
    """W3/B1: default temperature 0.7 (ctor override still wins)."""
    brain, client = make_brain([text_response("Hi.")], scenario, persona)
    assert brain._temperature == 0.7
    brain2, client2 = make_brain(
        [text_response("Hi."), text_response("Hi.")], scenario, persona, temperature=0.0
    )
    assert brain2._temperature == 0.0


async def test_text_response(scenario: Scenario, persona: Persona) -> None:
    brain, client = make_brain(
        [text_response("Hi, I need to change my flight.")], scenario, persona
    )
    turn = await brain.next_utterance("Thanks for calling, how can I help?")
    assert turn.text == "Hi, I need to change my flight."
    assert turn.end_call is False
    assert turn.end_reason is None
    assert isinstance(turn.raw, FakeResponse)  # raw carries the model response
    # generate_content received system_instruction, the end_call tool, and temperature.
    config = client.aio.models.calls[0]["config"]
    assert scenario.user_goal in config.system_instruction
    decls = config.tools[0].function_declarations
    assert [d.name for d in decls] == ["end_call"]
    assert config.temperature == 0.7
    assert config.thinking_config.thinking_level.value == "HIGH"


async def test_character_by_character_entity_is_tts_safe(
    scenario: Scenario, persona: Persona
) -> None:
    """D-ENTITY: grouped reading — letters spaced, digit runs paired, comma
    breath points. Same characters are still spoken."""
    brain, _ = make_brain([text_response("My confirmation code is X-K7 Q2P.")], scenario, persona)

    turn = await brain.next_utterance("What is your confirmation code?")

    # XK7Q2P -> letters "X K", digits "7", letters "Q", digits "2", letter "P".
    expected = _tts_safe_entity("XK7Q2P")  # default-seeded rng: no NATO hint fires
    assert turn.text == f"My confirmation code is {expected}."
    assert sorted(re.findall(r"[A-Z0-9]", (turn.text or "").rstrip(".").rsplit("is ", 1)[1])) == (
        sorted("XK7Q2P")
    )
    assert brain.history[-1]["parts"][0]["text"] == turn.text
    assert f"output exactly as: {expected}" in brain.system_prompt()


async def test_function_call_end(scenario: Scenario, persona: Persona) -> None:
    brain, _ = make_brain([end_call_response("goal_resolved")], scenario, persona)
    turn = await brain.next_utterance("Anything else? ... Goodbye!")
    assert turn.end_call is True
    assert turn.end_reason == "goal_resolved"
    assert turn.text is None


async def test_goodbye_before_hangup_enforced(scenario: Scenario, persona: Persona) -> None:
    """text + end_call in ONE response => goodbye turn now, pure end_call next."""
    brain, client = make_brain(
        [end_call_response("goal_resolved", text="Great, thanks so much. Bye!")],
        scenario,
        persona,
    )
    first = await brain.next_utterance("Your flight is changed. Anything else?")
    assert first.text == "Great, thanks so much. Bye!"
    assert first.end_call is False
    assert first.end_reason is None

    second = await brain.next_utterance("Goodbye, have a nice day!")
    assert second.text is None
    assert second.end_call is True
    assert second.end_reason == "goal_resolved"
    # The pure end_call turn was produced mechanically: no second model call.
    assert len(client.aio.models.calls) == 1


async def test_history_roles_grow(scenario: Scenario, persona: Persona) -> None:
    brain, client = make_brain(
        [text_response("I need to change flight AB1234."), text_response("To the 6pm departure.")],
        scenario,
        persona,
    )
    await brain.next_utterance("How can I help?")
    await brain.next_utterance("Sure — change it to when?")

    roles = [c["role"] for c in brain.history]
    assert roles == ["user", "model", "user", "model"]
    assert brain.history[0]["parts"][0]["text"] == "How can I help?"
    assert brain.history[1]["parts"][0]["text"] == "I need to change flight AB1234."
    assert brain.history[2]["parts"][0]["text"] == "Sure — change it to when?"
    assert brain.history[3]["parts"][0]["text"] == "To the 6pm departure."
    # The second model call saw the full prior history.
    assert len(client.aio.models.calls[1]["contents"]) == 3


async def test_opening_utterance(scenario: Scenario, persona: Persona) -> None:
    brain, _ = make_brain([text_response("Hello? I'd like to change a flight.")], scenario, persona)
    turn = await brain.opening_utterance()
    assert turn.text == "Hello? I'd like to change a flight."
    assert turn.end_call is False
    # The silent-agent placeholder is recorded as the user-role turn.
    assert brain.history[0]["role"] == "user"
    assert "you speak first" in brain.history[0]["parts"][0]["text"]


# ------------------------------------------------- D-ENTITY grouped reading


def test_entity_grouping_letters_spaced_digits_paired() -> None:
    """Letters individually spaced; digit runs paired/tripled with commas."""
    assert _tts_safe_entity("AB12CD34") == "A B, 12, C D, 34"
    assert _tts_safe_entity("AB1234") == "A B, 12, 34"
    assert _tts_safe_entity("A1234B") == "A, 12, 34, B"
    assert _tts_safe_entity("12345") == "12, 345"
    assert _tts_safe_entity("123456") == "12, 34, 56"
    assert _tts_safe_entity("1234567") == "12, 34, 567"
    assert _tts_safe_entity("XK7Q2P") == "X K, 7, Q, 2, P"


@pytest.mark.parametrize("value", ["AB12CD34", "a1b2", "9988776655", "Q2P"])
def test_entity_grouping_preserves_same_characters(value: str) -> None:
    """Judge-visible correctness: exactly the same alphanumerics are spoken."""
    rendered = _tts_safe_entity(value)
    assert re.sub(r"[^A-Z0-9]", "", rendered.upper()) == value.upper()


def test_entity_nato_hint_is_seeded_deterministic() -> None:
    """NATO hint fires ~15% of mentions, deterministically given the rng."""
    # Find seeds on each side of the p=0.15 coin.
    quiet_seed = next(s for s in range(1000) if random.Random(s).random() >= 0.15)
    hint_seed = next(s for s in range(1000) if random.Random(s).random() < 0.15)

    quiet = _tts_safe_entity("AB1234", random.Random(quiet_seed))
    hinted = _tts_safe_entity("AB1234", random.Random(hint_seed))

    assert quiet == "A B, 12, 34"
    assert hinted == ("A B, 12, 34, that's A as in Alfa, B as in Bravo")
    # Determinism: same seed => same rendering, again and again.
    assert _tts_safe_entity("AB1234", random.Random(hint_seed)) == hinted
    # Same characters spoken either way.
    assert re.sub(r"[^A-Z0-9]", "", hinted.upper()).startswith("AB1234")


async def test_entity_nato_hint_via_brain_seed(scenario: Scenario, persona: Persona) -> None:
    """The brain threads its seeded entity rng into normalization."""
    hint_seed = next(s for s in range(1000) if random.Random(s).random() < 0.15)
    expected = _tts_safe_entity("XK7Q2P", random.Random(hint_seed))
    brain, _ = make_brain(
        [text_response("It's XK7Q2P.")],
        scenario,
        persona,
        entity_rng_seed=hint_seed,
    )
    turn = await brain.next_utterance("Read that back to me.")
    assert turn.text == f"It's {expected}."


# --------------------------------------------------- D-DISFLUENCY humanize


def test_humanize_empty_and_short_text_untouched() -> None:
    rng = random.Random(1)
    assert humanize("", rng) == ""
    assert humanize("   ", rng) == "   "  # whitespace-only passes through
    for seed in range(50):
        out = humanize("Sure thing.", random.Random(seed))
        assert out == "Sure thing."  # < 5 words passes through


def test_humanize_zero_intensity_noop() -> None:
    text = "I really need to change my flight today please"
    for seed in range(50):
        assert humanize(text, random.Random(seed), intensity=0.0) == text


def test_humanize_deterministic_given_rng_state() -> None:
    text = "So I want to move my booking to Friday morning please"
    a = humanize(text, random.Random(11))
    b = humanize(text, random.Random(11))
    assert a == b
    outs = {humanize(text, random.Random(s)) for s in range(60)}
    assert len(outs) > 1  # different seeds actually vary the text


def test_humanize_filler_prefix_rate_and_form() -> None:
    text = "I need to check when my flight departs tomorrow"
    n = 600
    starts = [humanize(text, random.Random(s)).split()[0] for s in range(n)]
    fillers = {f.rstrip(",") for f in FILLER_PREFIXES}
    hits = sum(w.lower().rstrip(",") in fillers for w in starts)
    rate = hits / n
    assert 0.03 <= rate <= 0.16  # ~8% at intensity 1.0
    # Fired prefixes are capitalized versions of the canonical fillers.
    assert all(
        w in {f[0].upper() + f[1:] for f in FILLER_PREFIXES}
        for w in starts
        if w.lower().rstrip(",") in fillers
    )


def test_humanize_false_start_repeats_word() -> None:
    text = "I need to update the address on my account right now"
    outs = [humanize(text, random.Random(s)) for s in range(400)]
    doubled = [out for out in outs if re.search(r"\b(\w+) \1\b", out)]
    assert doubled  # ~5% of turns repeat one word
    match = re.search(r"\b(\w+) \1\b", doubled[0])
    assert match is not None


def test_humanize_hesitation_at_clause_boundary() -> None:
    text = "Yes sure, here is the reference number for you okay thanks"
    hes = "|".join(h.rstrip(",") for h in HESITATIONS)
    pattern = rf", ({hes}), "

    def has_hesitation(seed: int) -> bool:
        return re.search(pattern, humanize(text, random.Random(seed))) is not None

    assert any(has_hesitation(s) for s in range(500))  # ~6% insert one
    rate = sum(has_hesitation(s) for s in range(2000)) / 2000
    assert 0.01 <= rate <= 0.13


def test_humanize_never_corrupts_protected_tokens() -> None:
    """Digit runs, entity-like codes and yes/no words survive verbatim."""
    text = "yes my code AB12CD34 is tied to order 55021 so please confirm it now"
    for seed in range(300):
        out = humanize(text, random.Random(seed), intensity=3.0)
        assert "AB12CD34" in out  # entity-like code intact
        assert "55021" in out  # digit run intact
        assert re.search(r"\byes\b", out)  # decision word intact
        assert re.search(r"\bconfirm\b", out)


def test_humanize_intensity_scales_rates() -> None:
    text = "please move my appointment from morning to evening thanks"
    n = 800

    def changed(i: float) -> int:
        return sum(humanize(text, random.Random(s), intensity=i) != text for s in range(n))

    low, high = changed(0.25), changed(4.0)
    assert high > low * 2  # intensity scales how often text is touched


# ---------------------------------------------- F4/D2 struggle mode prompt


def test_system_prompt_without_noise_has_no_struggle_section(
    scenario: Scenario, persona: Persona
) -> None:
    """Default (severity None) and explicit 0 keep the legacy prompt."""
    for kw in ({}, {"noise_severity": None}, {"noise_severity": 0.0}):
        prompt = make_brain([], scenario, persona, **kw)[0].system_prompt()
        assert "Struggling" not in prompt


def test_system_prompt_struggle_section_gating_and_order(
    scenario: Scenario, persona: Persona
) -> None:
    """>0 appends struggle mode AFTER natural speech and BEFORE the call-end
    section; the HARD RULES stay supreme."""
    prompt = make_brain([], scenario, persona, noise_severity=0.3)[0].system_prompt()

    hard_idx = prompt.index("## HARD RULES")
    natural_idx = prompt.index("## Natural speaking style")
    struggle_idx = prompt.index("## Struggling through a bad line")
    ending_idx = prompt.index("## Ending the call")
    assert hard_idx < natural_idx < struggle_idx < ending_idx
    # The struggle section itself defers to the hard rules.
    assert "HARD RULES" in prompt[struggle_idx:ending_idx]
    assert "take precedence" in prompt[struggle_idx:ending_idx]


def test_system_prompt_unintelligible_reaction_rules(scenario: Scenario, persona: Persona) -> None:
    """D2: one short repeat-request for garbled/[unintelligible] input, in
    conversation language; never fabricate data over a mishearing."""
    prompt = make_brain([], scenario, persona, noise_severity=0.4)[0].system_prompt()
    struggle = prompt[prompt.index("## Struggling through a bad line") :]

    assert "[unintelligible]" in struggle
    assert "nahi suna" in struggle  # Hindi repeat-request example
    assert "ONCE" in struggle  # exactly one short repeat-request
    assert "same language" in struggle
    assert "NEVER invent, guess, or fill in data" in struggle
    assert "ask" in struggle  # ask rather than cover the mishearing
    assert "push through impatiently" in struggle  # occasional push-through


def test_system_prompt_overlap_talker_note_threshold(scenario: Scenario, persona: Persona) -> None:
    """Overlap phrasing allowed only at severity >= 0.66 — and bracketed
    markers like '[talks over]' are explicitly forbidden (never spoken)."""
    mid = make_brain([], scenario, persona, noise_severity=0.65)[0].system_prompt()
    assert "overlap" not in mid.lower()

    severe = make_brain([], scenario, persona, noise_severity=0.66)[0].system_prompt()
    struggle = severe[severe.index("## Struggling through a bad line") :]
    assert "overlapping" in struggle or "overlap" in struggle
    assert "[talks over]" in struggle  # named as forbidden
    assert "produced by the runtime" in struggle


def test_end_call_discipline_untouched_by_noise(scenario: Scenario, persona: Persona) -> None:
    """The ending-the-call section is byte-identical with and without noise."""
    clean = make_brain([], scenario, persona)[0].system_prompt()
    noisy = make_brain([], scenario, persona, noise_severity=1.0)[0].system_prompt()
    tail = "## Ending the call"
    assert clean[clean.index(tail) :] == noisy[noisy.index(tail) :]


def test_system_prompt_affective_directives(scenario: Scenario, persona: Persona) -> None:
    from trial_worker.simulator.state import AffectiveState

    # Neutral
    brain_neutral, _ = make_brain([], scenario, persona, affective_state=AffectiveState())
    assert "## Current Emotional State: NEUTRAL" in brain_neutral.system_prompt()

    # Frustrated
    brain_frustrated, _ = make_brain(
        [], scenario, persona, affective_state=AffectiveState(frustration=0.7)
    )
    prompt_frust = brain_frustrated.system_prompt()
    assert "## Current Emotional State: FRUSTRATED" in prompt_frust
    assert "frustration: 0.70" in prompt_frust
    assert "exasperated" in prompt_frust

    # Confused
    brain_confused, _ = make_brain(
        [], scenario, persona, affective_state=AffectiveState(confusion=0.8)
    )
    prompt_conf = brain_confused.system_prompt()
    assert "## Current Emotional State: CONFUSED" in prompt_conf
    assert "clarifying questions" in prompt_conf

    # Hurried
    brain_hurried, _ = make_brain(
        [], scenario, persona, affective_state=AffectiveState(hurriedness=0.9)
    )
    prompt_hurr = brain_hurried.system_prompt()
    assert "## Current Emotional State: HURRIED" in prompt_hurr
    assert "hurriedness: 0.90" in prompt_hurr

    # Relieved
    brain_relieved, _ = make_brain(
        [], scenario, persona, affective_state=AffectiveState(relief=0.6)
    )
    prompt_rel = brain_relieved.system_prompt()
    assert "## Current Emotional State: RELIEVED" in prompt_rel
    assert "thankful" in prompt_rel


def test_system_prompt_pragmatics_and_rambling_anchors(
    scenario: Scenario, persona: Persona
) -> None:
    brain, _ = make_brain([], scenario, persona)
    prompt = brain.system_prompt()

    assert "### Surface Stylistic Realization & Pragmatics" in prompt
    assert "Indirect speech acts" in prompt
    assert "Safe episodic rambling anchors" in prompt
    assert "Conversational cadence" in prompt


async def test_brain_dynamic_affective_state_transition(
    scenario: Scenario, persona: Persona
) -> None:
    from trial_worker.simulator.state import AffectiveState

    brain, client = make_brain([text_response("Hello")], scenario, persona)
    assert "NEUTRAL" in brain.system_prompt()

    # Transition to frustrated
    brain.set_affective_state(AffectiveState(frustration=0.75))
    assert "FRUSTRATED" in brain.system_prompt()

    # Pass in next_utterance
    turn = await brain.next_utterance(
        "Can I have your name?", affective_state=AffectiveState(confusion=0.85)
    )
    assert turn.text == "Hello"
    assert "CONFUSED" in brain.system_prompt()
