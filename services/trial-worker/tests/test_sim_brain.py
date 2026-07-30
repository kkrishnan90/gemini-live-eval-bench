"""Unit tests for the simulator brain (task 4.1). No network: scripted fake client."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from eval_schemas.scenario import DecisionNode, EntitySpec, Persona, Scenario
from trial_worker.simulator import SimulatorBrain
from trial_worker.simulator.brain import END_CALL_DECLARATION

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
    assert brain.model_id == "gemini-3.5-flash"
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
    assert config.temperature == 0.0
    assert config.thinking_config.thinking_level.value == "HIGH"


async def test_character_by_character_entity_is_tts_safe(
    scenario: Scenario, persona: Persona
) -> None:
    brain, _ = make_brain([text_response("My confirmation code is X-K7 Q2P.")], scenario, persona)

    turn = await brain.next_utterance("What is your confirmation code?")

    assert turn.text == "My confirmation code is X K 7 Q 2 P."
    assert brain.history[-1]["parts"][0]["text"] == turn.text
    assert "output exactly as: X K 7 Q 2 P" in brain.system_prompt()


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
