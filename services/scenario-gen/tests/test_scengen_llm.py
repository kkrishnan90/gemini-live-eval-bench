"""Unit tests for shared scenario-generation LLM retry behavior."""

from __future__ import annotations

import pytest
from fakes import FakeGenAIClient, json_response
from scenario_gen.llm import GenerationError, generate_json

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}


async def test_generate_json_retries_timeout_then_succeeds():
    client = FakeGenAIClient(
        responses=[json_response({"ok": True})],
        errors=[TimeoutError()],
    )

    result = await generate_json(
        client,
        model="gemini-3.5-flash",
        system="test",
        user="test",
        schema=SCHEMA,
        max_attempts=2,
        retry_backoff_s=0,
    )

    assert result == {"ok": True}
    assert len(client.calls) == 2


async def test_generate_json_reports_model_and_budget_after_timeout_exhaustion():
    client = FakeGenAIClient(errors=[TimeoutError(), TimeoutError(), TimeoutError()])

    with pytest.raises(
        GenerationError,
        match=r"gemini-3\.1-pro-preview.*180s.*3 attempts",
    ):
        await generate_json(
            client,
            model="gemini-3.1-pro-preview",
            system="test",
            user="test",
            schema=SCHEMA,
            retry_backoff_s=0,
        )

    assert len(client.calls) == 3


async def test_generate_json_does_not_retry_invalid_json():
    client = FakeGenAIClient(responses=[json_response({"ok": True})])
    client.responses[0].text = "not-json"

    with pytest.raises(GenerationError, match="invalid JSON"):
        await generate_json(
            client,
            model="gemini-3.5-flash",
            system="test",
            user="test",
            schema=SCHEMA,
            retry_backoff_s=0,
        )

    assert len(client.calls) == 1
