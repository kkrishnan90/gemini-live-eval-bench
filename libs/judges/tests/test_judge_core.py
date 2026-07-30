"""Judge core: rendering, hashing, retries, re-ask, audio parts (task 6.1)."""

from __future__ import annotations

import hashlib
import json

import pytest
from eval_judges.core import (
    REASK_SUFFIX,
    Judge,
    JudgeParseError,
    JudgePromptError,
    JudgeSpec,
)
from google.genai import errors
from judge_fakes import FakeGenAIClient, FakeResponse, json_response


def make_spec(tmp_path, prompt: str = "Goal: {goal}\nTrace: {trace}\n") -> JudgeSpec:
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text(prompt, encoding="utf-8")
    return JudgeSpec(
        name="test_judge",
        model_id="gemini-3.5-flash",
        prompt_file=prompt_file,
        response_schema={
            "type": "object",
            "properties": {"analysis": {"type": "string"}, "rating": {"type": "integer"}},
            "required": ["analysis", "rating"],
            "propertyOrdering": ["analysis", "rating"],
        },
    )


def transient_error(code: int = 503) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "boom", "status": "UNAVAILABLE"}})


class TestJudgeSpec:
    def test_prompt_hash_is_sha256_of_file_bytes(self, tmp_path):
        spec = make_spec(tmp_path, "hello {goal} {trace}")
        expected = hashlib.sha256(b"hello {goal} {trace}").hexdigest()
        assert spec.prompt_hash == expected

    def test_prompt_hash_stable_across_instances(self, tmp_path):
        a = make_spec(tmp_path)
        b = make_spec(tmp_path)
        assert a.prompt_hash == b.prompt_hash

    def test_render_fills_placeholders(self, tmp_path):
        spec = make_spec(tmp_path)
        rendered = spec.render(goal="book a flight", trace="user: hi")
        assert "book a flight" in rendered and "user: hi" in rendered
        assert "{" not in rendered

    def test_render_preserves_braces_inside_inserted_json(self, tmp_path):
        spec = make_spec(tmp_path)
        trace = '{"node_id":"verify_order", "metadata":{"attempt":1}}'

        rendered = spec.render(goal="close a food delivery complaint", trace=trace)

        assert trace in rendered

    def test_render_missing_var_raises(self, tmp_path):
        spec = make_spec(tmp_path)
        with pytest.raises(JudgePromptError):
            spec.render(goal="only one")

    def test_temperature_defaults_to_zero(self, tmp_path):
        assert make_spec(tmp_path).temperature == 0.0


class TestJudgeRun:
    async def test_happy_path(self, tmp_path):
        client = FakeGenAIClient([json_response({"analysis": "fine", "rating": 3})])
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")

        assert result.parsed == {"analysis": "fine", "rating": 3}
        assert result.rationale_first is True
        assert result.model_id == "gemini-3.5-flash"
        assert result.prompt_hash == make_spec(tmp_path).prompt_hash
        assert result.usage["total_token_count"] == 150

        call = client.calls[0]
        assert call.config.system_instruction.startswith("Goal: g")
        assert call.config.temperature == 0.0
        assert call.config.response_mime_type == "application/json"
        assert call.config.response_schema["propertyOrdering"] == ["analysis", "rating"]
        assert call.config.thinking_config.thinking_level.value == "HIGH"

    async def test_rationale_first_false_when_verdict_leads(self, tmp_path):
        # JSON object key order is preserved by json.loads — rating first here.
        raw = '{"rating": 3, "analysis": "afterthought"}'
        client = FakeGenAIClient([FakeResponse(text=raw)])
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")
        assert result.rationale_first is False

    async def test_transient_errors_retried_twice(self, tmp_path):
        client = FakeGenAIClient(
            [json_response({"analysis": "ok", "rating": 2})],
            errors=[transient_error(), transient_error(429)],
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")
        assert result.parsed["rating"] == 2
        assert len(client.calls) == 3

    async def test_transient_errors_exhausted_raise(self, tmp_path):
        client = FakeGenAIClient(
            [], errors=[transient_error(), transient_error(), transient_error()]
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        with pytest.raises(errors.APIError):
            await judge.judge(goal="g", trace="t")

    async def test_non_transient_error_not_retried(self, tmp_path):
        client = FakeGenAIClient([], errors=[transient_error(code=400)])
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        with pytest.raises(errors.APIError):
            await judge.judge(goal="g", trace="t")
        assert len(client.calls) == 1

    async def test_parse_failure_reasks_once_with_suffix(self, tmp_path):
        client = FakeGenAIClient(
            [
                FakeResponse(text="not json at all"),
                json_response({"analysis": "second try", "rating": 1}),
            ]
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")
        assert result.parsed["analysis"] == "second try"
        reask_text = client.calls[1].contents[0].parts[-1].text
        assert REASK_SUFFIX in reask_text

    async def test_double_parse_failure_raises(self, tmp_path):
        client = FakeGenAIClient([FakeResponse(text="nope"), FakeResponse(text="still nope")])
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        with pytest.raises(JudgeParseError):
            await judge.judge(goal="g", trace="t")

    async def test_missing_required_key_reasks_once(self, tmp_path):
        """Valid JSON that omits a schema-required key is a parse failure."""
        client = FakeGenAIClient(
            [
                json_response({"analysis": "forgot the verdict"}),  # no "rating"
                json_response({"analysis": "with verdict", "rating": 2}),
            ]
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")
        assert result.parsed["rating"] == 2
        reask_text = client.calls[1].contents[0].parts[-1].text
        assert REASK_SUFFIX in reask_text

    async def test_missing_required_key_twice_raises(self, tmp_path):
        client = FakeGenAIClient(
            [
                json_response({"analysis": "no rating"}),
                json_response({"rating": 3}),  # still missing "analysis"
            ]
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        with pytest.raises(JudgeParseError):
            await judge.judge(goal="g", trace="t")

    async def test_audio_parts_precede_text(self, tmp_path):
        client = FakeGenAIClient([json_response({"analysis": "heard it", "rating": 3})])
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        pcm = b"\x00\x01" * 100
        await judge.judge(
            goal="g", trace="t", audio=[(pcm, "audio/pcm;rate=16000"), (pcm, "audio/wav")]
        )
        parts = client.calls[0].contents[0].parts
        assert len(parts) == 3
        assert parts[0].inline_data.data == pcm
        assert parts[0].inline_data.mime_type == "audio/pcm;rate=16000"
        assert parts[1].inline_data.mime_type == "audio/wav"
        assert parts[2].text  # text content last

    async def test_json_array_response_is_parse_failure(self, tmp_path):
        client = FakeGenAIClient(
            [
                FakeResponse(text=json.dumps([1, 2, 3])),
                json_response({"analysis": "obj", "rating": 2}),
            ]
        )
        judge = Judge(client, make_spec(tmp_path), retry_base_delay=0)
        result = await judge.judge(goal="g", trace="t")
        assert result.parsed["rating"] == 2
