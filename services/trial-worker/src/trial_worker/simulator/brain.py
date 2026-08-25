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

import random
import re
from dataclasses import dataclass
from typing import Any

from eval_schemas.scenario import DecisionNode, EntitySpec, Persona, Scenario
from google.genai import types
from trial_worker.simulator.state import AffectiveState

DEFAULT_BRAIN_MODEL = "gemini-3.5-flash"
DEFAULT_TEMPERATURE = 0.7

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

#: Fallback RNG for the NATO-hint coin flip when no rng is passed in
#: (fixed seed keeps existing call sites deterministic).
_DEFAULT_ENTITY_RNG = random.Random(0)

#: NATO phonetic alphabet, used for occasional letter-by-letter hints.
_NATO_ALPHABET: dict[str, str] = {
    "A": "Alfa",
    "B": "Bravo",
    "C": "Charlie",
    "D": "Delta",
    "E": "Echo",
    "F": "Foxtrot",
    "G": "Golf",
    "H": "Hotel",
    "I": "India",
    "J": "Juliett",
    "K": "Kilo",
    "L": "Lima",
    "M": "Mike",
    "N": "November",
    "O": "Oscar",
    "P": "Papa",
    "Q": "Quebec",
    "R": "Romeo",
    "S": "Sierra",
    "T": "Tango",
    "U": "Uniform",
    "V": "Victor",
    "W": "Whiskey",
    "X": "X-ray",
    "Y": "Yankee",
    "Z": "Zulu",
}

#: Seed used for the entity-hint RNG when the caller provides none.
DEFAULT_ENTITY_RNG_SEED = 0

_PROB_NATO_HINT = 0.15

_NATURAL_SPEECH_SECTION = (
    "## Natural speaking style\n"
    "You are a real person on a phone call, not a form being read aloud. Vary your "
    "phrasing from turn to turn — never repeat the same sentence structure twice in a "
    "row. Mix short replies with occasional longer ones; real speech is uneven. It is "
    "fine to use an occasional conversational filler ('um', 'well', 'you know'), a "
    "false start you immediately correct, or a brief aside. Write text that is easy to "
    "speak aloud naturally: contractions, everyday words, and a rhythm that carries "
    "natural prosody rather than formal written prose.\n\n"
    "### Surface Stylistic Realization & Pragmatics\n"
    "- Indirect speech acts: Formulate requests naturally using conversational pragmatics "
    "('Could you check if...', 'I was hoping to change...', 'Is there any way to...').\n"
    "- Safe episodic rambling anchors: You may include brief, grounded everyday context "
    "('I'm on my way to pick up the kids', 'I'm parked outside right now') to sound authentic, "
    "provided it never introduces false constraints, changes your actual goal, or conflicts with HARD RULES.\n"
    "- Conversational cadence: Balance direct answers with natural conversational flow.\n"
    "If any of this conflicts with the HARD RULES above, follow the HARD RULES — they always take precedence."
)

#: Severity at or above which overlap-talker phrasing is also allowed (F4).
_OVERLAP_SEVERITY_THRESHOLD = 0.66


def _emotional_state_section(affective_state: AffectiveState) -> str:
    """Emotional directive prompt block conditioned on the caller's affective state."""
    mood = affective_state.primary_mood
    frust = affective_state.frustration
    conf = affective_state.confusion
    hurr = affective_state.hurriedness
    rel = affective_state.relief

    if mood == "frustrated":
        return (
            f"## Current Emotional State: FRUSTRATED (frustration: {frust:.2f})\n"
            "You are feeling annoyed, impatient, or irritated (e.g. from repetitions, delays, "
            "or unhelpful responses). Express this naturally through:\n"
            "- Sharper, shorter phrasing and exasperated remarks ('Look, I already gave you that...', 'Can we please just get this resolved?').\n"
            "- Contrastive emphasis or exasperated sighs when repeating information.\n"
            "- Boundary invariant: NEVER fabricate data, alter your goal invariants, or violate decision rules out of frustration."
        )
    elif mood == "confused":
        return (
            f"## Current Emotional State: CONFUSED (confusion: {conf:.2f})\n"
            "You are feeling uncertain, hesitant, or unclear about what the agent is asking. Express this naturally through:\n"
            "- Hesitations, clarifying questions, or asking the agent to repeat/clarify ('Wait, which number do you mean?', 'Is that the one on the card?').\n"
            "- Pausing to check information before confirming.\n"
            "- Boundary invariant: NEVER invent fake information or agree to incorrect choices; stick to your true entities and goal invariants."
        )
    elif mood == "hurried":
        return (
            f"## Current Emotional State: HURRIED (hurriedness: {hurr:.2f})\n"
            "You are in a rush and need to complete this quickly. Express this naturally through:\n"
            "- Brisk, concise sentences and urgent requests ('Quickly please', 'I have to jump on another call in two minutes').\n"
            "- Urging the agent forward while still providing necessary details.\n"
            "- Boundary invariant: Do not skip necessary verifications or truncate critical entity numbers."
        )
    elif mood == "relieved":
        return (
            f"## Current Emotional State: RELIEVED (relief: {rel:.2f})\n"
            "You are feeling relieved and appreciative as progress is made or your issue is resolved. Express this naturally through:\n"
            "- Warm, thankful phrasing ('Oh wonderful, thank you so much!', 'That's a huge relief').\n"
            "- Pleasant and cooperative tone for remaining closing steps.\n"
            "- Boundary invariant: Confirm details accurately and maintain proper closing goodbye discipline."
        )
    else:
        return (
            "## Current Emotional State: NEUTRAL\n"
            "You are calm, attentive, and cooperative. Speak in a balanced conversational tone, "
            "responding clearly and helpfully to the agent."
        )

_STRUGGLE_MODE_SECTION = (
    "## Struggling through a bad line\n"
    "The connection right now is noisy: parts of what the agent says may reach you "
    "garbled, clipped, or as [unintelligible]. React like a real caller would:\n"
    "- When you could not properly hear the agent, ask ONCE, briefly and naturally, "
    "for a repeat — in the same language the conversation is in (e.g. 'Sorry, nahi "
    "suna — phir se?' or 'Sorry, you broke up — can you say that again?') — then move "
    "on with your goal. Do not keep asking about the same thing.\n"
    "- NEVER invent, guess, or fill in data to cover something you misheard. If you "
    "are not sure what was said, say so and ask. A wrong guess is worse than asking "
    "again.\n"
    "- You may occasionally push through impatiently despite the noise ('hello? "
    "hello? sun rahe ho?', 'are you there?') — but your actual requests and answers "
    "still follow the decision rules exactly.\n"
    "- If any of this conflicts with the HARD RULES above, follow the HARD RULES — "
    "they always take precedence."
)

#: Appended to the struggle section when noise severity >= 0.66 (F4): the
#: caller may phrase lines as if talking over the agent. Overlap itself is
#: produced by the runtime audio layer — bracketed markers must never appear
#: in spoken text.
_OVERLAP_TALKER_NOTE = (
    "- Talkers often overlap on a line this bad. You may phrase short replies so they "
    "would start while the agent is still finishing — insistent, cutting in. Do NOT "
    "write stage directions or bracketed markers such as '[talks over]': they would "
    "be read aloud. Any overlapping speech is produced by the runtime, never by text."
)


def _struggle_mode_section(noise_severity: float) -> str:
    """Struggle-mode prompt block for the given noise severity (F4/D2)."""
    if noise_severity >= _OVERLAP_SEVERITY_THRESHOLD:
        return f"{_STRUGGLE_MODE_SECTION}\n{_OVERLAP_TALKER_NOTE}"
    return _STRUGGLE_MODE_SECTION


def _group_digits(digits: str) -> list[str]:
    """Chunk a digit run into pairs/triples (never a trailing single).

    3 -> [3], 4 -> 2+2, 5 -> 2+3, 6 -> 2+2+2, 7 -> 2+2+3.
    """
    n = len(digits)
    if n <= 3:
        return [digits]
    chunks: list[str] = []
    pos = 0
    while pos < n:
        remaining = n - pos
        if remaining == 1:
            chunks[-1] += digits[pos]
            break
        if remaining == 3:
            chunks.append(digits[pos:])
            break
        chunks.append(digits[pos : pos + 2])
        pos += 2
    return chunks


def _tts_safe_entity(value: str, rng: random.Random | None = None) -> str:
    """Render ``value`` so TTS reads every character, grouped like a real caller.

    Letters are spoken individually (space-separated); digit runs are grouped
    into pairs/triples with comma breath points ("A B, 12, 34"). With ~15%
    probability per mention (drawn from ``rng`` when given), a NATO-alphabet
    hint for the letters is appended — the same characters are still spoken
    either way, so judge-visible correctness is preserved.
    """
    chars = [char.upper() for char in value if char.isalnum()]
    if not chars:
        return value

    # Maximal runs of letters / digits.
    runs: list[tuple[str, bool]] = []  # (run_text, is_digit_run)
    for char in chars:
        is_digit = char.isdigit()
        if runs and runs[-1][1] == is_digit:
            runs[-1] = (runs[-1][0] + char, is_digit)
        else:
            runs.append((char, is_digit))

    parts: list[str] = []
    for run, is_digit in runs:
        if is_digit:
            parts.extend(_group_digits(run))
        else:
            parts.append(" ".join(run))
    rendered = ", ".join(parts)

    if rng is not None and rng.random() < _PROB_NATO_HINT:
        letters = [char for char in chars if char.isalpha() and char in _NATO_ALPHABET]
        if letters:
            hint = ", ".join(f"{letter} as in {_NATO_ALPHABET[letter]}" for letter in letters)
            rendered = f"{rendered}, that's {hint}"
    return rendered


def _normalize_entity_mentions(
    text: str,
    entities: list[EntitySpec],
    rng: random.Random | None = None,
) -> str:
    """Canonicalize known character-by-character entities in simulator output."""
    rng = rng if rng is not None else _DEFAULT_ENTITY_RNG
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
            lambda _m, v=entity.value, r=rng: _tts_safe_entity(v, r),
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
        *,
        entity_rng_seed: int | None = None,
        noise_severity: float | None = None,
        affective_state: AffectiveState | None = None,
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
            entity_rng_seed: optional seed for the entity-NATO-hint RNG
                (D-ENTITY); when omitted, a fixed default seed is used so
                behavior stays deterministic (and a module-level seeded
                fallback keeps bare helper call sites working).
            noise_severity: 0..1 SNR-derived noise level (F4/D2); ``None`` or
                0 keeps the prompt unchanged. When > 0 a struggle-mode section
                is appended after the natural-speech section: react to
                garbled/[unintelligible] input with one short repeat-request,
                never fabricate data over a mishearing. At >= 0.66 overlap-
                talker phrasing is also allowed (without any bracketed stage
                directions — those would be read aloud).
            affective_state: dynamic emotional and cognitive state from the
                simulator state machine (frustration, confusion, hurriedness,
                relief).
        """
        self._client = client
        self.model_id = model_id
        self._scenario = scenario
        self._persona = persona
        self._temperature = temperature
        self.noise_severity = noise_severity if noise_severity is not None else 0.0
        self.affective_state = affective_state if affective_state is not None else AffectiveState()
        self._entity_rng = random.Random(
            DEFAULT_ENTITY_RNG_SEED if entity_rng_seed is None else entity_rng_seed
        )
        self._history: list[dict[str, Any]] = []
        self._pending_end_reason: str | None = None

    def set_affective_state(self, state: AffectiveState) -> None:
        """Update the current affective state for subsequent turns."""
        self.affective_state = state

    @property
    def history(self) -> list[dict[str, Any]]:
        """The running conversation (user/model content dicts). Read-only use."""
        return self._history

    # ----------------------------------------------------------- prompt build

    def system_prompt(self, affective_state: AffectiveState | None = None) -> str:
        s = self._scenario
        current_affective = (
            affective_state if affective_state is not None else self.affective_state
        )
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
        # Appended AFTER the hard rules so metric rules keep precedence (B2).
        sections.append(_NATURAL_SPEECH_SECTION)
        # Dynamic emotional directive based on affective state
        sections.append(_emotional_state_section(current_affective))
        # Struggle mode sits after natural speech, still below the HARD RULES
        # (F4/D2); the ending-the-call section stays untouched and last.
        if self.noise_severity > 0:
            sections.append(_struggle_mode_section(self.noise_severity))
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

    async def next_utterance(
        self, agent_said: str, *, affective_state: AffectiveState | None = None
    ) -> BrainTurn:
        """Decide the user's next move given what the agent just said.

        ``agent_said`` is recorded as a ``user``-role turn (the brain *is*
        the model; the agent is its interlocutor). Empty string means the
        agent has not spoken — produce the opening utterance.
        """
        if affective_state is not None:
            self.affective_state = affective_state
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
            text = _normalize_entity_mentions(text, self._scenario.entities, self._entity_rng)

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
