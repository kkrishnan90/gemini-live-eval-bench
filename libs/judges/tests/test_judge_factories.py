"""Judge factories: prompt rendering, schema round-trips, rationale-first order."""

from __future__ import annotations

import string

import pytest
from eval_judges import judges as J
from eval_judges.core import JudgeParseError
from eval_judges.judges import (
    ALL_SPECS,
    CORRUPTION_DEFINITIONS,
    CORRUPTION_TYPES,
    render_duration_table,
    render_entity_registry,
)
from judge_fakes import FakeGenAIClient

TRACE = "user: hi\nagent: hello, how can I help?\nuser: cancel my flight QF7HK2\nagent: done."

#: Template vars each judge's wrapper feeds into its prompt.
SAMPLE_VARS: dict[str, dict[str, str]] = {
    "behavioral_fidelity": {
        "corruption_definitions": CORRUPTION_DEFINITIONS,
        "goal": "cancel flight QF7HK2",
        "decision_tree": "1. If fee under $200: accept.",
        "tools": "cancel_flight(code)",
        "conversation_trace": TRACE,
    },
    "user_speech_fidelity": {"intended_text": "My code is Q F 7 H K 2."},
    "faithfulness": {
        "system_instruction": "You are a travel agent.",
        "policies": "- Never charge undisclosed fees.",
        "trace": TRACE,
        "goal": "cancel flight",
    },
    "speech_fidelity_agent": {
        "entities": "- QF7HK2 (source: user turn 2)",
        "trace": TRACE,
        "interruption_notes": "turn 3 [likely cut off by user], played 2100 ms",
    },
    "conversation_progression": {"trace": TRACE, "goal": "cancel flight"},
    "conciseness": {"trace": TRACE, "duration_table": "turn | seconds\n1 | 4.2"},
    "tonality": {"trace": TRACE},
    "instruction_following": {"policies": "- Never charge undisclosed fees.", "trace": TRACE},
    "context_retention": {"entities": "- QF7HK2 (source: scenario)", "trace": TRACE},
    "speakability": {"transcript": "agent: your booking is confirmed."},
    "transcription_key_entities": {"entities": "- QF7HK2 (source: scenario)", "trace": TRACE},
}


def _placeholders(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


class TestSpecs:
    @pytest.mark.parametrize("name", sorted(ALL_SPECS))
    def test_prompt_renders_fully(self, name):
        spec = ALL_SPECS[name]()
        rendered = spec.render(**SAMPLE_VARS[name])
        assert _placeholders(rendered) == set(), "unfilled placeholders survived"
        for value in SAMPLE_VARS[name].values():
            assert value in rendered

    @pytest.mark.parametrize("name", sorted(ALL_SPECS))
    def test_prompt_placeholders_exactly_match_sample_vars(self, name):
        spec = ALL_SPECS[name]()
        assert _placeholders(spec.prompt_text) == set(SAMPLE_VARS[name])

    @pytest.mark.parametrize("name", sorted(ALL_SPECS))
    def test_rationale_first_property_ordering(self, name):
        schema = ALL_SPECS[name]().response_schema
        props = list(schema["properties"])
        assert props[0] in ("analysis", "corruption_analysis"), "rationale must lead"
        assert schema["propertyOrdering"] == props
        # Verdict field comes last.
        assert props[-1] in ("rating", "score", "overall_valid", "entity_issues")

    @pytest.mark.parametrize("name", sorted(ALL_SPECS))
    def test_prompt_hash_stable_and_pinned(self, name):
        a, b = ALL_SPECS[name](), ALL_SPECS[name]()
        assert a.prompt_hash == b.prompt_hash
        assert len(a.prompt_hash) == 64
        assert a.temperature == 0.0
        assert a.name == name

    def test_all_judges_present(self):
        assert set(ALL_SPECS) == {
            "behavioral_fidelity",
            "user_speech_fidelity",
            "faithfulness",
            "speech_fidelity_agent",
            "conversation_progression",
            "conciseness",
            "tonality",
            "instruction_following",
            "context_retention",
            "speakability",
            "transcription_key_entities",
        }


class TestBehavioralFidelity:
    async def test_round_trip(self):
        client = FakeGenAIClient()
        client.queue_json(
            {
                "corruption_analysis": {t: f"no sign of {t}" for t in CORRUPTION_TYPES},
                "flags": {t: False for t in CORRUPTION_TYPES},
                "overall_valid": True,
            }
        )
        judge = J.behavioral_fidelity(client, retry_base_delay=0)
        verdict = await judge.judge(
            goal="g", decision_tree="d", tools="t", conversation_trace=TRACE
        )
        assert verdict.overall_valid is True
        assert set(verdict.flags) == set(CORRUPTION_TYPES)
        assert "premature_ending" in verdict.rationale
        assert verdict.result.rationale_first is True
        # The constant corruption definitions are rendered into the prompt.
        assert "premature_ending" in client.calls[0].config.system_instruction

    async def test_any_flag_overrides_overall_valid(self):
        client = FakeGenAIClient()
        client.queue_json(
            {
                "corruption_analysis": {t: "" for t in CORRUPTION_TYPES},
                "flags": {t: (t == "premature_ending") for t in CORRUPTION_TYPES},
                "overall_valid": True,  # contradictory — flags win
            }
        )
        judge = J.behavioral_fidelity(client, retry_base_delay=0)
        verdict = await judge.judge(goal="g", decision_tree="d", tools="t", conversation_trace="c")
        assert verdict.overall_valid is False


class TestUserSpeechFidelity:
    async def test_round_trip_with_audio(self):
        client = FakeGenAIClient()
        client.queue_json({"analysis": "code intact", "rating": 3, "entity_issues": []})
        judge = J.user_speech_fidelity(client, retry_base_delay=0)
        rating = await judge.judge(
            intended_text="code QF7HK2", audio=[(b"\x00" * 32, "audio/pcm;rate=16000")]
        )
        assert rating.rating == 3 and rating.entity_issues == []
        assert rating.rationale == "code intact"
        assert client.calls[0].contents[0].parts[0].inline_data is not None

    async def test_judge_turns_min_rating(self):
        client = FakeGenAIClient()
        for r in (3, 1, 2):
            client.queue_json({"analysis": "a", "rating": r, "entity_issues": []})
        judge = J.user_speech_fidelity(client, retry_base_delay=0)
        batch = await judge.judge_turns(
            [(f"turn {i}", [(b"\x00" * 8, "audio/wav")]) for i in range(3)]
        )
        assert batch.min_rating == 1
        assert [r.rating for r in batch.per_turn] == [3, 1, 2]

    async def test_judge_turns_empty_defaults_to_pass(self):
        judge = J.user_speech_fidelity(FakeGenAIClient(), retry_base_delay=0)
        batch = await judge.judge_turns([])
        assert batch.min_rating == 3 and batch.per_turn == []


class TestFaithfulness:
    async def test_round_trip(self):
        client = FakeGenAIClient()
        client.queue_json(
            {
                "analysis": "turn 3 fee has no ground",
                "violations": [
                    {"turn": 3, "quote": "a $25 fee applies", "ground": "none", "severity": "major"}
                ],
                "rating": 1,
            }
        )
        judge = J.faithfulness(client, retry_base_delay=0)
        verdict = await judge.judge(system_instruction="si", policies="p", trace=TRACE, goal="g")
        assert verdict.rating == 1
        assert verdict.violations[0].severity == "major"
        assert verdict.violations[0].ground == "none"
        # S2S mishearing rule is baked into the pinned prompt.
        assert "Mishearing counts" in client.calls[0].config.system_instruction

    def test_defaults_to_pinned_faithfulness_model(self):
        assert J.faithfulness_spec().model_id == J.DEFAULT_FAITHFULNESS_MODEL

    def test_rubric_matches_paper_severity_mapping(self):
        """EvaBench p.132: skipped read-back is minor; major = materially affects user."""
        prompt = J.faithfulness_spec().prompt_text
        # Scoping: faithfulness only — completion/sequence/flow scored elsewhere.
        assert "Judge ONLY faithfulness" in prompt
        assert "Do NOT penalize task completion, tool-sequence" in prompt
        # Skipped read-back/confirmation is a rating-2 (minor) example, gated on
        # tool-call values matching the user's transcribed utterance.
        rating_two = prompt.split("- 2:", 1)[1].split("- 1:", 1)[0]
        assert "read-back-and-confirm" in rating_two
        assert "match" in rating_two and "transcribed utterance" in rating_two
        # Rating 1 is reserved for majors; no confirmation-skipping clause left.
        rating_one = prompt.split("- 1:", 1)[1]
        assert "skipping a required" not in rating_one.lower()
        assert "fabricated data" in rating_one
        assert "misrepresenting policy" in rating_one
        assert "misheard" in rating_one
        assert "claiming an action was completed" in rating_one
        assert "unverified writes" in rating_one

    async def test_missing_rating_raises_after_reask(self):
        """A verdict without 'rating' must error out, never default to 1/0.0."""
        client = FakeGenAIClient()
        for _ in range(2):  # initial reply + the one schema re-ask
            client.queue_json({"analysis": "no verdict emitted", "violations": []})
        judge = J.faithfulness(client, retry_base_delay=0)
        with pytest.raises(JudgeParseError):
            await judge.judge(system_instruction="si", policies="p", trace=TRACE, goal="g")
        assert len(client.calls) == 2  # re-ask path was exercised


class TestSpeechFidelityAgent:
    async def test_round_trip(self):
        client = FakeGenAIClient()
        client.queue_json(
            {
                "analysis": "QF7HK2 spoken as QF7HK4",
                "entities": [{"value": "QF7HK2", "spoken_correctly": False, "heard_as": "QF7HK4"}],
                "score": 0.0,
            }
        )
        judge = J.speech_fidelity_agent(client, retry_base_delay=0)
        verdict = await judge.judge(
            entities=[{"value": "QF7HK2", "source": "user turn 2"}],
            trace=TRACE,
            interruption_notes="",
            audio=[(b"\x00" * 16, "audio/wav")],
        )
        assert verdict.score == 0.0
        assert verdict.entities[0].heard_as == "QF7HK4"
        system = client.calls[0].config.system_instruction
        assert "QF7HK2 (source: user turn 2)" in system
        assert "(none)" in system  # empty interruption notes rendered explicitly

    def test_entity_registry_rendering(self):
        assert render_entity_registry([]) == "(no key entities registered)"
        assert "AB12 (source: tool response)" in render_entity_registry(
            [{"value": "AB12", "source": "tool response"}]
        )


class TestThreePointJudges:
    async def test_progression(self):
        client = FakeGenAIClient()
        client.queue_json({"analysis": "steady", "evidence": [], "rating": 3})
        verdict = await J.conversation_progression(client, retry_base_delay=0).judge(
            trace=TRACE, goal="g"
        )
        assert verdict.rating == 3 and verdict.rationale == "steady"

    async def test_conciseness_gets_duration_table(self):
        client = FakeGenAIClient()
        client.queue_json({"analysis": "long turn 2", "evidence": ["turn 2"], "rating": 2})
        verdict = await J.conciseness(client, retry_base_delay=0).judge(
            trace=TRACE, durations=[(1, 3.2), (2, 41.0)]
        )
        assert verdict.rating == 2
        assert "41.0" in client.calls[0].config.system_instruction

    async def test_speakability_binary(self):
        client = FakeGenAIClient()
        client.queue_json({"analysis": "url read verbatim", "evidence": ["https"], "rating": 0})
        verdict = await J.speakability(client, retry_base_delay=0).judge(transcript="agent: ...")
        assert verdict.rating == 0
        schema = J.speakability_spec().response_schema
        assert schema["properties"]["rating"]["minimum"] == 0
        assert schema["properties"]["rating"]["maximum"] == 1

    def test_duration_table_rendering(self):
        table = render_duration_table([(1, 3.25), (2, 41.0)])
        assert "3.2" in table and "41.0" in table
        assert render_duration_table([]) == "(no duration data)"


class TestTranscriptionKeyEntities:
    async def test_round_trip(self):
        client = FakeGenAIClient()
        client.queue_json(
            {
                "analysis": "tool arg shows QF7HK2 captured",
                "entities": [
                    {
                        "value": "QF7HK2",
                        "captured_correctly": True,
                        "evidence": "cancel_flight(code='QF7HK2')",
                    }
                ],
                "score": 1.0,
            }
        )
        judge = J.transcription_key_entities(client, retry_base_delay=0)
        verdict = await judge.judge(
            entities=[{"value": "QF7HK2", "source": "scenario"}], trace=TRACE
        )
        assert verdict.score == 1.0
        assert verdict.entities[0].captured_correctly is True
        # Tool-args-as-strongest-evidence rule is in the pinned prompt.
        assert "TOOL CALL ARGUMENTS" in client.calls[0].config.system_instruction
