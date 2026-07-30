"""Scriptable google-genai fakes for scenario-gen tests (no network).

Two flavors:

- :class:`FakeGenAIClient` — a FIFO queue of scripted responses (same shape
  as libs/judges/tests/judge_fakes.py).
- :class:`DispatchingFakeClient` — routes on the ``STAGE:`` marker embedded
  in each pipeline prompt's system instruction, so multi-stage pipeline tests
  don't depend on exact call ordering.
"""

from __future__ import annotations

import json
from collections.abc import Callable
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


def json_response(payload: dict[str, Any]) -> FakeResponse:
    return FakeResponse(text=json.dumps(payload))


class _FakeModels:
    def __init__(self, owner) -> None:
        self._owner = owner

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        return await self._owner._serve(model, contents, config)


class _FakeAio:
    def __init__(self, owner) -> None:
        self.models = _FakeModels(owner)


class FakeGenAIClient:
    """FIFO-scripted stand-in for google-genai's async generate_content."""

    def __init__(self, responses: list[Any] | None = None, errors: list[Exception] | None = None):
        self.responses: list[Any] = list(responses or [])
        self.errors: list[Exception] = list(errors or [])
        self.calls: list[RecordedCall] = []
        self.aio = _FakeAio(self)

    def queue_json(self, payload: dict[str, Any]) -> None:
        self.responses.append(json_response(payload))

    async def _serve(self, model: str, contents: Any, config: Any) -> Any:
        self.calls.append(RecordedCall(model=model, contents=contents, config=config))
        if self.errors:
            raise self.errors.pop(0)
        if not self.responses:
            raise AssertionError("FakeGenAIClient ran out of scripted responses")
        response = self.responses.pop(0)
        if callable(response):
            response = response(model, contents, config)
        return response


#: handler signature: (model, contents:str, config) -> payload dict
StageHandler = Callable[[str, str, Any], dict[str, Any]]


class DispatchingFakeClient:
    """Routes each call to a handler keyed by the ``STAGE:`` prompt marker."""

    def __init__(self, handlers: dict[str, StageHandler]):
        self.handlers = dict(handlers)
        self.calls: list[RecordedCall] = []
        self.aio = _FakeAio(self)

    async def _serve(self, model: str, contents: Any, config: Any) -> Any:
        self.calls.append(RecordedCall(model=model, contents=contents, config=config))
        system = getattr(config, "system_instruction", "") or ""
        for marker, handler in self.handlers.items():
            if marker in system:
                return json_response(handler(model, str(contents), config))
        raise AssertionError(f"no handler for system prompt: {system[:120]!r}")
