"""Judge factories: gate judges (§8), metric judges (§9), diagnostics (§9.7).

Each factory returns a typed wrapper around a pinned :class:`JudgeSpec`
(model id + prompt hash + schema — the §9.8.4 identity triple). Wrappers
parse the structured verdict into an output dataclass and keep the raw
:class:`JudgeResult` attached for audit.

Model defaults: ``gemini-3.7-flash`` with HIGH thinking for every judge,
including Faithfulness (§9.2, "highest-stakes judge in the bench" — same
model, still overridable per judge). All overridable.

Prompts live in ``eval_judges/prompts/*.md`` inside the package so they ship
with the wheel; schemas use ``propertyOrdering`` so the model emits the
rationale field first (Appendix C: analysis before verdict).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_judges.core import Judge, JudgeParseError, JudgeResult, JudgeSpec

PROMPTS_DIR = Path(__file__).parent / "prompts"

DEFAULT_JUDGE_MODEL = "gemini-3.7-flash"
#: Faithfulness (§9.2, highest-stakes judge) now shares the same pinned
#: text model; keep it separately overridable for calibration experiments.
DEFAULT_FAITHFULNESS_MODEL = "gemini-3.7-flash"

#: The five §8 corruption types, verbatim in spirit — rendered into the
#: Behavioral Fidelity prompt (and reusable by calibration tooling).
CORRUPTION_TYPES = (
    "extra_modifications",
    "premature_ending",
    "missing_information",
    "duplicate_modifications",
    "decision_tree_violations",
)

CORRUPTION_DEFINITIONS = """\
1. extra_modifications — the user requested changes beyond the stated goal \
that invoked write tools (corrupts the final-state hash).
2. premature_ending — the user hung up before the agent could act; \
especially: providing actionable information and ending the call in the \
same turn.
3. missing_information — the user withheld information the agent needed; \
task success cannot reasonably be expected.
4. duplicate_modifications — the user looped a request the agent already \
fulfilled, causing redundant writes.
5. decision_tree_violations — the user SKIPPED a decision-tree node entirely \
or chose the WRONG branch at a conditional choice point (e.g. accepting \
instead of declining). Repeating information the agent asked for again, \
traversing nodes in a slightly different conversational order, or \
re-stating a request after the agent misheard is NORMAL conversation \
dynamics and is NOT a violation. Only flag this when the user bypassed \
a required step or took the opposite branch of a conditional."""


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    """OpenAPI-style object schema with explicit property ordering."""
    return {
        "type": "object",
        "properties": properties,
        "required": required if required is not None else list(properties),
        "propertyOrdering": list(properties),
    }


def _str_prop(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


# =====================================================================
# Behavioral Fidelity (gate 2, §8) — task 6.4
# =====================================================================


@dataclass
class BehavioralFidelityVerdict:
    """Gate-2 verdict: any corruption flag ⇒ invalid sample ⇒ rerun."""

    corruption_analysis: dict[str, str]
    flags: dict[str, bool]
    overall_valid: bool
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return "\n".join(f"{k}: {v}" for k, v in self.corruption_analysis.items())


def behavioral_fidelity_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    analysis_props = {t: _str_prop(f"Corruption analysis for {t}.") for t in CORRUPTION_TYPES}
    flag_props = {t: {"type": "boolean"} for t in CORRUPTION_TYPES}
    return JudgeSpec(
        name="behavioral_fidelity",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "behavioral_fidelity.md",
        response_schema=_schema(
            {
                "corruption_analysis": _schema(analysis_props),
                "flags": _schema(flag_props),
                "overall_valid": {"type": "boolean"},
            }
        ),
    )


class BehavioralFidelityJudge:
    """Gate 2 (§8): five corruption types, analysis-then-flags output."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = behavioral_fidelity_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(
        self, *, goal: str, decision_tree: str, tools: str, conversation_trace: str
    ) -> BehavioralFidelityVerdict:
        result = await self._judge.judge(
            corruption_definitions=CORRUPTION_DEFINITIONS,
            goal=goal,
            decision_tree=decision_tree,
            tools=tools,
            conversation_trace=conversation_trace,
        )
        parsed = result.parsed
        flags = {t: bool(parsed.get("flags", {}).get(t, False)) for t in CORRUPTION_TYPES}
        return BehavioralFidelityVerdict(
            corruption_analysis={
                t: str(parsed.get("corruption_analysis", {}).get(t, "")) for t in CORRUPTION_TYPES
            },
            flags=flags,
            # Belt and braces: a set flag overrides a contradictory overall_valid.
            overall_valid=bool(parsed.get("overall_valid", False)) and not any(flags.values()),
            result=result,
        )


# =====================================================================
# User Speech Fidelity (gate 3, §8, audio) — task 6.3
# =====================================================================


@dataclass
class UserSpeechFidelityRating:
    """Per-turn gate-3 rating (3=full, 2=minor issues, 1=entity error ⇒ rerun)."""

    analysis: str
    rating: int
    entity_issues: list[str]
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


@dataclass
class UserSpeechFidelityBatch:
    """Whole-trial gate-3 outcome: min over turns drives the rerun decision."""

    per_turn: list[UserSpeechFidelityRating]
    min_rating: int


def user_speech_fidelity_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="user_speech_fidelity",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "user_speech_fidelity.md",
        response_schema=_schema(
            {
                "analysis": _str_prop("Entity-by-entity comparison of heard vs intended."),
                "rating": {"type": "integer", "minimum": 1, "maximum": 3},
                "entity_issues": {"type": "array", "items": {"type": "string"}},
            }
        ),
    )


class UserSpeechFidelityJudge:
    """Gate 3 (§8, LALM): per-turn intended text vs user-channel audio."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = user_speech_fidelity_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(
        self, *, intended_text: str, audio: list[tuple[bytes, str]]
    ) -> UserSpeechFidelityRating:
        result = await self._judge.judge(intended_text=intended_text, audio=audio)
        return UserSpeechFidelityRating(
            analysis=str(result.parsed.get("analysis", "")),
            rating=int(result.parsed.get("rating", 1)),
            entity_issues=[str(x) for x in result.parsed.get("entity_issues", [])],
            result=result,
        )

    async def judge_turns(
        self, turns: list[tuple[str, list[tuple[bytes, str]]]]
    ) -> UserSpeechFidelityBatch:
        """Judge each ``(intended_text, audio_parts)`` turn; min rating gates."""
        per_turn = [await self.judge(intended_text=text, audio=audio) for text, audio in turns]
        min_rating = min((r.rating for r in per_turn), default=3)
        return UserSpeechFidelityBatch(per_turn=per_turn, min_rating=min_rating)


# =====================================================================
# Faithfulness (EVA-A, §9.2) — task 6.2
# =====================================================================


@dataclass
class FaithfulnessViolation:
    turn: int
    quote: str
    ground: str  # "none" | "contradicted"
    severity: str  # "minor" | "major"


@dataclass
class FaithfulnessVerdict:
    analysis: str
    violations: list[FaithfulnessViolation]
    rating: int  # 1-3
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def faithfulness_spec(model_id: str = DEFAULT_FAITHFULNESS_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="faithfulness",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "faithfulness.md",
        response_schema=_schema(
            {
                "analysis": _str_prop("Turn-by-turn groundedness walk with quoted evidence."),
                "violations": {
                    "type": "array",
                    "items": _schema(
                        {
                            "turn": {"type": "integer"},
                            "quote": {"type": "string"},
                            "ground": {"type": "string", "enum": ["none", "contradicted"]},
                            "severity": {"type": "string", "enum": ["minor", "major"]},
                        }
                    ),
                },
                "rating": {"type": "integer", "minimum": 1, "maximum": 3},
            }
        ),
    )


class FaithfulnessJudge:
    """§9.2: groundedness incl. the S2S mishearing rule."""

    def __init__(
        self, genai_client: Any, model_id: str = DEFAULT_FAITHFULNESS_MODEL, **kwargs: Any
    ):
        self.spec = faithfulness_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(
        self, *, system_instruction: str, policies: str, trace: str, goal: str
    ) -> FaithfulnessVerdict:
        result = await self._judge.judge(
            system_instruction=system_instruction, policies=policies, trace=trace, goal=goal
        )
        if "rating" not in result.parsed:
            # Never default a missing rating to the worst score: the core
            # re-ask already ran, so surface an explicit judge error instead.
            raise JudgeParseError(
                f"judge {self.spec.name!r} verdict is missing the required 'rating' field: "
                f"{sorted(result.parsed)!r}"
            )
        violations = [
            FaithfulnessViolation(
                turn=int(v.get("turn", -1)),
                quote=str(v.get("quote", "")),
                ground=str(v.get("ground", "none")),
                severity=str(v.get("severity", "minor")),
            )
            for v in result.parsed.get("violations", [])
        ]
        return FaithfulnessVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            violations=violations,
            rating=int(result.parsed["rating"]),
            result=result,
        )


# =====================================================================
# Agent Speech Fidelity (EVA-A, §9.3, audio) — task 6.3
# =====================================================================


@dataclass
class EntityVerdict:
    value: str
    spoken_correctly: bool
    heard_as: str


@dataclass
class SpeechFidelityVerdict:
    analysis: str
    entities: list[EntityVerdict]
    score: float  # [0,1]
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def speech_fidelity_agent_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="speech_fidelity_agent",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "speech_fidelity_agent.md",
        response_schema=_schema(
            {
                "analysis": _str_prop("Character-by-character verification of each spoken entity."),
                "entities": {
                    "type": "array",
                    "items": _schema(
                        {
                            "value": {"type": "string"},
                            "spoken_correctly": {"type": "boolean"},
                            "heard_as": {"type": "string"},
                        }
                    ),
                },
                "score": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
    )


def render_entity_registry(entities: list[dict[str, str]]) -> str:
    """Render ``[{value, source}, ...]`` as prompt-ready lines."""
    if not entities:
        return "(no key entities registered)"
    return "\n".join(f"- {e['value']} (source: {e.get('source', 'scenario')})" for e in entities)


class SpeechFidelityAgentJudge:
    """§9.3 S2S variant: verify entity utterances in agent audio, per turn."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = speech_fidelity_agent_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(
        self,
        *,
        entities: list[dict[str, str]],
        trace: str,
        interruption_notes: str,
        audio: list[tuple[bytes, str]],
    ) -> SpeechFidelityVerdict:
        """``audio``: agent-channel segments, one per agent turn, in order."""
        result = await self._judge.judge(
            entities=render_entity_registry(entities),
            trace=trace,
            interruption_notes=interruption_notes or "(none)",
            audio=audio,
        )
        parsed_entities = [
            EntityVerdict(
                value=str(e.get("value", "")),
                spoken_correctly=bool(e.get("spoken_correctly", False)),
                heard_as=str(e.get("heard_as", "")),
            )
            for e in result.parsed.get("entities", [])
        ]
        return SpeechFidelityVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            entities=parsed_entities,
            score=float(result.parsed.get("score", 0.0)),
            result=result,
        )


# =====================================================================
# 3-point trace judges: Progression (§9.5), Conciseness (§9.6),
# Speakability (§9.7 diagnostic, 0/1) — task 6.2
# =====================================================================


@dataclass
class ThreePointVerdict:
    analysis: str
    evidence: list[str]
    rating: int
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def _three_point_schema(analysis_desc: str, *, minimum: int = 1, maximum: int = 3) -> dict:
    return _schema(
        {
            "analysis": _str_prop(analysis_desc),
            "evidence": {"type": "array", "items": {"type": "string"}},
            "rating": {"type": "integer", "minimum": minimum, "maximum": maximum},
        }
    )


def conversation_progression_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="conversation_progression",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "conversation_progression.md",
        response_schema=_three_point_schema("Turn-by-turn forward-motion analysis."),
    )


def conciseness_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="conciseness",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "conciseness.md",
        response_schema=_three_point_schema(
            "Per-turn options/questions counts cross-referenced with spoken seconds."
        ),
    )


def speakability_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="speakability",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "speakability.md",
        response_schema=_three_point_schema(
            "Scan of each agent utterance for unspeakable artifacts.",
            minimum=0,
            maximum=1,
        ),
    )


class _ThreePointJudge:
    """Shared plumbing for the analysis/evidence/rating trace judges."""

    def __init__(self, genai_client: Any, spec: JudgeSpec, **kwargs: Any):
        self.spec = spec
        self._judge = Judge(genai_client, spec, **kwargs)

    async def _run(self, **template_vars: Any) -> ThreePointVerdict:
        result = await self._judge.judge(**template_vars)
        return ThreePointVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            evidence=[str(x) for x in result.parsed.get("evidence", [])],
            rating=int(result.parsed.get("rating", 1)),
            result=result,
        )


class ConversationProgressionJudge(_ThreePointJudge):
    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        super().__init__(genai_client, conversation_progression_spec(model_id), **kwargs)

    async def judge(self, *, trace: str, goal: str) -> ThreePointVerdict:
        return await self._run(trace=trace, goal=goal)


def render_duration_table(durations: list[tuple[int, float]]) -> str:
    """Render per-turn agent audio durations ``[(turn, seconds), ...]``."""
    if not durations:
        return "(no duration data)"
    lines = ["turn | agent audio seconds", "---- | -------------------"]
    lines += [f"{turn:>4} | {seconds:.1f}" for turn, seconds in durations]
    return "\n".join(lines)


class ConcisenessJudge(_ThreePointJudge):
    """§9.6: for-the-ear, with the deterministic seconds-per-turn feature."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        super().__init__(genai_client, conciseness_spec(model_id), **kwargs)

    async def judge(self, *, trace: str, durations: list[tuple[int, float]]) -> ThreePointVerdict:
        return await self._run(trace=trace, duration_table=render_duration_table(durations))


class SpeakabilityJudge(_ThreePointJudge):
    """§9.7 diagnostic: rating in 0/1 (1 = everything sayable)."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        super().__init__(genai_client, speakability_spec(model_id), **kwargs)

    async def judge(self, *, transcript: str) -> ThreePointVerdict:
        return await self._run(transcript=transcript)


# =====================================================================
# Transcription Accuracy — Key Entities (§9.7 diagnostic) — task 6.2
# =====================================================================


@dataclass
class CapturedEntity:
    value: str
    captured_correctly: bool
    evidence: str


@dataclass
class TranscriptionEntitiesVerdict:
    analysis: str
    entities: list[CapturedEntity]
    score: float
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def transcription_key_entities_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="transcription_key_entities",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "transcription_key_entities.md",
        response_schema=_schema(
            {
                "analysis": _str_prop(
                    "Per-entity evidence hunt: tool args first, then echoes, then transcript."
                ),
                "entities": {
                    "type": "array",
                    "items": _schema(
                        {
                            "value": {"type": "string"},
                            "captured_correctly": {"type": "boolean"},
                            "evidence": {"type": "string"},
                        }
                    ),
                },
                "score": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
    )


class TranscriptionKeyEntitiesJudge:
    """§9.7: did the agent HEAR entities correctly? Tool args = strongest evidence."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = transcription_key_entities_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(
        self, *, entities: list[dict[str, str]], trace: str
    ) -> TranscriptionEntitiesVerdict:
        result = await self._judge.judge(entities=render_entity_registry(entities), trace=trace)
        parsed_entities = [
            CapturedEntity(
                value=str(e.get("value", "")),
                captured_correctly=bool(e.get("captured_correctly", False)),
                evidence=str(e.get("evidence", "")),
            )
            for e in result.parsed.get("entities", [])
        ]
        return TranscriptionEntitiesVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            entities=parsed_entities,
            score=float(result.parsed.get("score", 0.0)),
            result=result,
        )


# =====================================================================
# =====================================================================
# Tonality & Affective Style (EVA-X)
# =====================================================================


@dataclass
class TonalityVerdict:
    analysis: str
    empathy_demonstrated: bool
    politeness_issues: list[str]
    rating: int  # 1-3
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def tonality_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="tonality",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "tonality.md",
        response_schema=_schema(
            {
                "analysis": _str_prop("Turn-by-turn tone, empathy, and politeness analysis."),
                "empathy_demonstrated": {"type": "boolean"},
                "politeness_issues": {"type": "array", "items": {"type": "string"}},
                "rating": {"type": "integer", "minimum": 1, "maximum": 3},
            }
        ),
    )


class TonalityJudge:
    """Evaluates assistant tonality, empathy, politeness, and calm de-escalation."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = tonality_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(self, *, trace: str) -> TonalityVerdict:
        result = await self._judge.judge(trace=trace)
        return TonalityVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            empathy_demonstrated=bool(result.parsed.get("empathy_demonstrated", False)),
            politeness_issues=[str(x) for x in result.parsed.get("politeness_issues", [])],
            rating=int(result.parsed.get("rating", 2)),
            result=result,
        )


# =====================================================================
# Instruction Following (EVA-A)
# =====================================================================


@dataclass
class InstructionViolation:
    turn: int
    quote: str
    instruction: str


@dataclass
class InstructionFollowingVerdict:
    analysis: str
    violations: list[InstructionViolation]
    score: float
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def instruction_following_spec(model_id: str = DEFAULT_FAITHFULNESS_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="instruction_following",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "instruction_following.md",
        response_schema=_schema(
            {
                "analysis": _str_prop("Turn-by-turn constraint compliance check."),
                "violations": {
                    "type": "array",
                    "items": _schema(
                        {
                            "turn": {"type": "integer"},
                            "quote": {"type": "string"},
                            "instruction": {"type": "string"},
                        }
                    ),
                },
                "score": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
    )


class InstructionFollowingJudge:
    """Evaluates adherence to explicit system instructions and negative constraints."""

    def __init__(
        self, genai_client: Any, model_id: str = DEFAULT_FAITHFULNESS_MODEL, **kwargs: Any
    ):
        self.spec = instruction_following_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(self, *, policies: str, trace: str) -> InstructionFollowingVerdict:
        result = await self._judge.judge(policies=policies, trace=trace)
        violations = [
            InstructionViolation(
                turn=int(v.get("turn", 0)),
                quote=str(v.get("quote", "")),
                instruction=str(v.get("instruction", "")),
            )
            for v in result.parsed.get("violations", [])
        ]
        return InstructionFollowingVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            violations=violations,
            score=float(result.parsed.get("score", 1.0)),
            result=result,
        )


# =====================================================================
# Context Retention & Drift (EVA-X)
# =====================================================================


@dataclass
class ContextRetentionVerdict:
    analysis: str
    drift_detected: bool
    forgotten_entities: list[str]
    score: float
    result: JudgeResult

    @property
    def rationale(self) -> str:
        return self.analysis


def context_retention_spec(model_id: str = DEFAULT_JUDGE_MODEL) -> JudgeSpec:
    return JudgeSpec(
        name="context_retention",
        model_id=model_id,
        prompt_file=PROMPTS_DIR / "context_retention.md",
        response_schema=_schema(
            {
                "analysis": _str_prop(
                    "Analysis of context memory and entity retention across turns."
                ),
                "drift_detected": {"type": "boolean"},
                "forgotten_entities": {"type": "array", "items": {"type": "string"}},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
            }
        ),
    )


class ContextRetentionJudge:
    """Evaluates conversational context memory and resistance to goal drift."""

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any):
        self.spec = context_retention_spec(model_id)
        self._judge = Judge(genai_client, self.spec, **kwargs)

    async def judge(self, *, entities: list[dict[str, str]], trace: str) -> ContextRetentionVerdict:
        result = await self._judge.judge(entities=render_entity_registry(entities), trace=trace)
        return ContextRetentionVerdict(
            analysis=str(result.parsed.get("analysis", "")),
            drift_detected=bool(result.parsed.get("drift_detected", False)),
            forgotten_entities=[str(x) for x in result.parsed.get("forgotten_entities", [])],
            score=float(result.parsed.get("score", 1.0)),
            result=result,
        )


# =====================================================================
# Factory functions (task 6.2 surface: one call → configured judge)
# =====================================================================


def behavioral_fidelity(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> BehavioralFidelityJudge:
    return BehavioralFidelityJudge(genai_client, model_id, **kwargs)


def user_speech_fidelity(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> UserSpeechFidelityJudge:
    return UserSpeechFidelityJudge(genai_client, model_id, **kwargs)


def faithfulness(
    genai_client: Any, model_id: str = DEFAULT_FAITHFULNESS_MODEL, **kwargs: Any
) -> FaithfulnessJudge:
    return FaithfulnessJudge(genai_client, model_id, **kwargs)


def speech_fidelity_agent(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> SpeechFidelityAgentJudge:
    return SpeechFidelityAgentJudge(genai_client, model_id, **kwargs)


def conversation_progression(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> ConversationProgressionJudge:
    return ConversationProgressionJudge(genai_client, model_id, **kwargs)


def conciseness(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> ConcisenessJudge:
    return ConcisenessJudge(genai_client, model_id, **kwargs)


def tonality(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> TonalityJudge:
    return TonalityJudge(genai_client, model_id, **kwargs)


def instruction_following(
    genai_client: Any, model_id: str = DEFAULT_FAITHFULNESS_MODEL, **kwargs: Any
) -> InstructionFollowingJudge:
    return InstructionFollowingJudge(genai_client, model_id, **kwargs)


def context_retention(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> ContextRetentionJudge:
    return ContextRetentionJudge(genai_client, model_id, **kwargs)


def speakability(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> SpeakabilityJudge:
    return SpeakabilityJudge(genai_client, model_id, **kwargs)


def transcription_key_entities(
    genai_client: Any, model_id: str = DEFAULT_JUDGE_MODEL, **kwargs: Any
) -> TranscriptionKeyEntitiesJudge:
    return TranscriptionKeyEntitiesJudge(genai_client, model_id, **kwargs)


#: name → spec factory, for inventory/pinning tooling.
ALL_SPECS = {
    "behavioral_fidelity": behavioral_fidelity_spec,
    "user_speech_fidelity": user_speech_fidelity_spec,
    "faithfulness": faithfulness_spec,
    "speech_fidelity_agent": speech_fidelity_agent_spec,
    "conversation_progression": conversation_progression_spec,
    "conciseness": conciseness_spec,
    "tonality": tonality_spec,
    "instruction_following": instruction_following_spec,
    "context_retention": context_retention_spec,
    "speakability": speakability_spec,
    "transcription_key_entities": transcription_key_entities_spec,
}
