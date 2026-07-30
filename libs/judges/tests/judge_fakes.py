"""Scriptable google-genai fakes for eval-judges tests (no network)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeUsage:
    prompt_token_count: int = 100
    candidates_token_count: int = 50
    total_token_count: int = 150


@dataclass
class FakeResponse:
    text: str
    usage_metadata: FakeUsage = field(default_factory=FakeUsage)


@dataclass
class RecordedCall:
    model: str
    contents: Any
    config: Any


class _FakeModels:
    def __init__(self, owner: FakeGenAIClient) -> None:
        self._owner = owner

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        owner = self._owner
        owner.calls.append(RecordedCall(model=model, contents=contents, config=config))
        if owner.errors:
            raise owner.errors.pop(0)
        if not owner.responses:
            raise AssertionError("FakeGenAIClient ran out of scripted responses")
        response = owner.responses.pop(0)
        if callable(response):
            response = response(model, contents, config)
        return response


class _FakeAio:
    def __init__(self, owner: FakeGenAIClient) -> None:
        self.models = _FakeModels(owner)


class FakeGenAIClient:
    """Scripted stand-in for google-genai's async generate_content surface.

    ``responses``: queue of :class:`FakeResponse` (or callables returning one);
    ``errors``: exceptions raised (and consumed) before any response is served.
    """

    def __init__(self, responses: list[Any] | None = None, errors: list[Exception] | None = None):
        self.responses: list[Any] = list(responses or [])
        self.errors: list[Exception] = list(errors or [])
        self.calls: list[RecordedCall] = []
        self.aio = _FakeAio(self)

    def queue_json(self, payload: dict[str, Any]) -> None:
        self.responses.append(FakeResponse(text=json.dumps(payload)))


def json_response(payload: dict[str, Any]) -> FakeResponse:
    return FakeResponse(text=json.dumps(payload))
