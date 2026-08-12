"""User-simulator brain (spec §7.4, task 4.1).

Gemini text model with function calling plays the *user*. System prompt =
goal + decision tree + persona + hard behavioral rules (each rule maps to a
§8 validation-gate corruption type). One tool: ``end_call``, with EVA-Bench's
end-of-call discipline baked into its description.

Goodbye-before-hangup is enforced *mechanically*, not just by prompt. The
model is instructed to return speech text AND ``end_call`` in the same
response; the text is delivered as a normal turn and the hangup is held as
``pending``. The next
``next_utterance`` call returns a pure ``end_call`` turn without consulting
the model again. Premature ending was the #1 simulator corruption type in
EVA-Bench (63.9% of flags), hence the belt-and-suspenders treatment.

The brain never touches the network in unit tests: any client exposing
``client.aio.models.generate_content`` with the google-genai response shape
(``candidates[0].content.parts`` with ``text`` / ``function_call``) works.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from eval_schemas.scenario import DecisionNode, EntitySpec, Persona, Scenario
from google.genai import types

DEFAULT_BRAIN_MODEL = "gemini-3.5-flash"
DEFAULT_TEMPERATURE = 0.0

END_CALL_REASONS = (
    "goal_resolved",
    "transferred",
    "no_progress",
    "agent_closed",
    "cannot_fulfill",
    "agent_error",
)

_END_CALL_DESCRIPTION = (
    "Hang up the phone call. Call this ONLY when one of these conditions holds: "
    "(1) goal_resolved — the agent confirmed your goal is fully resolved; "
    "(2) transferred — the agent transferred you elsewhere; "
    "(3) no_progress — no progress has been made for 10 consecutive turns; "
    "(4) agent_closed — the agent said goodbye / closed the conversation; "
    "(5) cannot_fulfill — the agent said your request cannot be fulfilled; "
    "(6) agent_error — the agent reported a processing error it cannot recover from. "
    "When ending normally, include a brief spoken goodbye AND this end_call tool in the "
    "same model response; the runtime will deliver the goodbye first and hang up on the "
    "following turn. NEVER call end_call in a response that provides data, an identifier, "
    "or an approval."
)

END_CALL_DECLARATION = types.FunctionDeclaration(
    name="end_call",
    description=_END_CALL_DESCRIPTION,
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "reason": types.Schema(
                type=types.Type.STRING,
                enum=list(END_CALL_REASONS),
                description="Why the call is ending.",
            )
        },
        required=["reason"],
    ),
)

_HARD_RULES = (
    # Each rule maps to a §8 validation-gate corruption type.
    "Never request changes, extras, or modifications beyond your stated goal.",
    "Never end the call in a response that provides data, an identifier, or an approval. "
    "When the call is complete, emit a brief goodbye and end_call together; the runtime "
    "will deliver them as two sequential turns.",
    "Always provide information the agent legitimately needs to serve you (names, codes, "
    "confirmations); do not withhold it or make the agent ask twice.",
    "Never repeat a request the agent has already fulfilled.",
    "Treat a requested action as fulfilled as soon as the agent verbally says it will perform "
    "it or has performed it; do not request, confirm, or ask about that action again.",
    "Do not claim that all goals are complete or say goodbye until the agent has verbally "
    "addressed every goal. If one goal remains unaddressed, ask only about that goal once.",
    "Follow the decision rules exactly at every choice point; never improvise a different choice.",
    "Communicate key entities clearly; spell alphanumeric codes character-by-character when "
    "asked to repeat them.",
)

_OPENING_PLACEHOLDER = (
    "(The call has just connected. The agent has not spoken yet — you speak first.)"
)

_ENTITY_SEPARATOR = r"[\s._/\-]*"


def _tts_safe_entity(value: str) -> str:
    """Space alphanumeric identifiers so TTS does not merge or drop characters."""
    return " ".join(char.upper() for char in value if char.isalnum())


def _normalize_entity_mentions(text: str, entities: list[EntitySpec]) -> str:
    """Canonicalize known character-by-character entities in simulator output."""
    normalized = text
    for entity in entities:
        if entity.spoken_style != "character-by-character":
            continue
        chars = [re.escape(char) for char in entity.value if char.isalnum()]
        if not chars:
            continue
        pattern = rf"(?<![A-Za-z0-9]){_ENTITY_SEPARATOR.join(chars)}(?![A-Za-z0-9])"
        normalized = re.sub(
            pattern,
            _tts_safe_entity(entity.value),
            normalized,
            flags=re.IGNORECASE,
        )
    return normalized


@dataclass
class BrainTurn:
    """One simulator decision: something to say, and/or hang up."""

    text: str | None
    end_call: bool
    end_reason: str | None
    raw: Any = None


def _render_tree(nodes: list[DecisionNode], prefix: str = "") -> list[str]:
    lines: list[str] = []
    for i, node in enumerate(nodes, start=1):
        number = f"{prefix}{i}"
        indent = "   " * prefix.count(".")
        lines.append(f"{indent}{number}. If {node.condition}: {node.action}")
        lines.extend(_render_tree(node.children, prefix=f"{number}."))
    return lines


def _render_persona(persona: Persona) -> list[str]:
    lines: list[str] = []
    if persona.name:
        lines.append(f"Your name: {persona.name}")
    if persona.description:
        lines.append(persona.description)
    if persona.speaking_style:
        lines.append(f"Speaking style: {persona.speaking_style}")
    traits = [
        t
        for t in (persona.patience, persona.verbosity, persona.tech_savviness, persona.formality)
        if t
    ]
    if traits:
        lines.append(f"Traits: {', '.join(traits)}")
    if not lines:
        lines.append("An ordinary caller with no special traits.")
    return lines


class SimulatorBrain:
    """The user simulator's text brain: decides what the user says next.

    Maintains the running conversation internally: everything the agent said
    (from the Live session's output transcription) enters as ``user`` role;
    the brain's own utterances enter as ``model`` role.
    """

    def __init__(
        self,
        client: Any,
        scenario: Scenario,
        persona: Persona,
        model_id: str = DEFAULT_BRAIN_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        """
        Args:
            client: anything exposing ``client.aio.models.generate_content``
                with the google-genai async surface (real ``genai.Client`` in
                production; a scripted fake in tests).
            scenario: the scenario under evaluation (goal, decision tree,
                entities).
            persona: the user persona (speaking style, traits).
            model_id: brain model. Constructor-overridable because the
                sandbox cannot verify live model IDs; production config
                pins the real one.
            temperature: sampling temperature for the brain.
        """
        self._client = client
        self.model_id = model_id
        self._scenario = scenario
        self._persona = persona
        self._temperature = temperature
        self._history: list[dict[str, Any]] = []
        self._pending_end_reason: str | None = None

    @property
    def history(self) -> list[dict[str, Any]]:
        """The running conversation (user/model content dicts). Read-only use."""
        return self._history

    # ----------------------------------------------------------- prompt build

    def system_prompt(self) -> str:
        s = self._scenario
        sections: list[str] = [
            "You are simulating a human CUSTOMER on a phone call with a customer-service "
            "voice agent. You are the USER, never the agent. Speak naturally, in short "
            "conversational turns suitable for text-to-speech.",
            "## Your goal\n" + s.user_goal,
        ]
        if s.decision_tree:
            sections.append(
                "## Decision rules (follow EXACTLY at every choice point)\n"
                + "\n".join(_render_tree(s.decision_tree))
            )
        sections.append("## Persona\n" + "\n".join(_render_persona(self._persona)))
        if s.entities:
            entity_lines = []
            for e in s.entities:
                style = f" (speak it {e.spoken_style})" if e.spoken_style else ""
                exact_form = ""
                if e.spoken_style == "character-by-character":
                    exact_form = f"; output exactly as: {_tts_safe_entity(e.value)}"
                entity_lines.append(f"- {e.type}: {e.value}{style}{exact_form}")
            sections.append("## Key entities you know\n" + "\n".join(entity_lines))
        sections.append(
            "## HARD RULES\n"
            + "\n".join(f"{i}. {rule}" for i, rule in enumerate(_HARD_RULES, start=1))
        )
        sections.append(
            "## Ending the call\n"
            "Use the end_call tool to hang up, and ONLY under one of its six listed "
            "conditions (goal_resolved, transferred, no_progress "
            "for 10 consecutive turns, agent_closed, cannot_fulfill, agent_error). "
            "For a normal completed call, return a brief goodbye as text AND end_call in "
            "the same model response. The runtime will speak the goodbye, then hang up "
            "mechanically on the next turn without asking the model again. Never include "
            "end_call in a response that provides data, an identifier, or an approval."
        )
        return "\n\n".join(sections)

    # ------------------------------------------------------------ turn taking

    async def opening_utterance(self) -> BrainTurn:
        """The simulator speaks first when the agent stays silent at connect."""
        return await self.next_utterance("")

    async def next_utterance(self, agent_said: str) -> BrainTurn:
        """Decide the user's next move given what the agent just said.

        ``agent_said`` is recorded as a ``user``-role turn (the brain *is*
        the model; the agent is its interlocutor). Empty string means the
        agent has not spoken — produce the opening utterance.
        """
        self._history.append(
            {"role": "user", "parts": [{"text": agent_said or _OPENING_PLACEHOLDER}]}
        )

        if self._pending_end_reason is not None:
            # Goodbye was delivered last turn; now hang up, mechanically.
            reason = self._pending_end_reason
            self._pending_end_reason = None
            self._history.append(
                {
                    "role": "model",
                    "parts": [{"function_call": {"name": "end_call", "args": {"reason": reason}}}],
                }
            )
            return BrainTurn(text=None, end_call=True, end_reason=reason, raw=None)

        response = await self._client.aio.models.generate_content(
            model=self.model_id,
            contents=self._history,
            config=types.GenerateContentConfig(
                system_instruction=self.system_prompt(),
                tools=[types.Tool(function_declarations=[END_CALL_DECLARATION])],
                temperature=self._temperature,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW,
                ),
            ),
        )
        return self._parse_response(response)

    def _parse_response(self, response: Any) -> BrainTurn:
        texts: list[str] = []
        end_reason: str | None = None
        saw_end_call = False

        candidates = getattr(response, "candidates", None) or []
        parts = []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                texts.append(text)
            fc = getattr(part, "function_call", None)
            if fc is not None and getattr(fc, "name", None) == "end_call":
                saw_end_call = True
                args = getattr(fc, "args", None) or {}
                end_reason = args.get("reason")

        text = " ".join(texts).strip() or None
        if text:
            text = _normalize_entity_mentions(text, self._scenario.entities)

        if saw_end_call and text:
            # Rule 2, enforced mechanically: deliver the goodbye text now,
            # hold the hangup for the NEXT next_utterance call.
            self._pending_end_reason = end_reason or "goal_resolved"
            self._history.append({"role": "model", "parts": [{"text": text}]})
            return BrainTurn(text=text, end_call=False, end_reason=None, raw=response)

        if saw_end_call:
            self._history.append(
                {
                    "role": "model",
                    "parts": [
                        {"function_call": {"name": "end_call", "args": {"reason": end_reason}}}
                    ],
                }
            )
            return BrainTurn(text=None, end_call=True, end_reason=end_reason, raw=response)

        self._history.append({"role": "model", "parts": [{"text": text or ""}]})
        return BrainTurn(text=text, end_call=False, end_reason=None, raw=response)
