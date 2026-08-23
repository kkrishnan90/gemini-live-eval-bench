"""Shared LLM plumbing: structured-JSON generation with bounded retries.

Clients are **injected, never constructed here** (same policy as eval-judges;
findings.md: text models resolve on the GLOBAL Vertex endpoint, the caller
owns client construction). Anything exposing
``client.aio.models.generate_content`` with the google-genai response shape
works, so unit tests stay offline.

Every attempt is wrapped in ``asyncio.wait_for`` (default 180 s). Timed-out
attempts are retried with bounded backoff so transient Vertex latency does not
fail an entire generation job, while a wedged model call still has a hard cap.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from google.genai import types

#: Brain/generation default (live-verified on account-pocs; findings.md).
DEFAULT_BRAIN_MODEL = "gemini-3.5-flash"
#: Consistency/adversarial passes + stress-test default.
DEFAULT_REVIEW_MODEL = "gemini-3.1-pro-preview"

LLM_TIMEOUT_S = 180.0
LLM_MAX_ATTEMPTS = 3
LLM_RETRY_BACKOFF_S = 2.0

logger = logging.getLogger(__name__)


class GenerationError(RuntimeError):
    """The model produced no usable structured output."""


async def generate_json(
    client: Any,
    *,
    model: str,
    system: str,
    user: str,
    schema: dict[str, Any],
    temperature: float = 0.4,
    seed: int | None = None,
    timeout_s: float = LLM_TIMEOUT_S,
    max_attempts: int = LLM_MAX_ATTEMPTS,
    retry_backoff_s: float = LLM_RETRY_BACKOFF_S,
) -> dict[str, Any]:
    """One structured-output call; returns the parsed JSON object.

    Raises :class:`GenerationError` on unparseable/non-object output and after
    all timed-out attempts are exhausted.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        seed=seed,
        response_mime_type="application/json",
        response_schema=schema,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.HIGH,
        ),
    )
    response = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(model=model, contents=user, config=config),
                timeout=timeout_s,
            )
            break
        except TimeoutError as exc:
            if attempt == max_attempts:
                raise GenerationError(
                    f"model {model!r} timed out after {timeout_s:g}s "
                    f"on each of {max_attempts} attempts"
                ) from exc
            delay = retry_backoff_s * 2 ** (attempt - 1)
            logger.warning(
                "model %s timed out after %ss (attempt %s/%s); retrying in %ss",
                model,
                timeout_s,
                attempt,
                max_attempts,
                delay,
            )
            await asyncio.sleep(delay)

    assert response is not None
    text = getattr(response, "text", None) or ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"model {model!r} returned invalid JSON: {text[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise GenerationError(f"model {model!r} returned non-object JSON: {text[:200]!r}")
    return parsed


def parse_json_field(raw: str, field_name: str) -> dict[str, Any]:
    """Parse a JSON-object-as-string schema field (used for open-shaped DBs).

    Vertex structured output requires closed object schemas (``properties``),
    so free-form objects like scenario DBs travel as JSON strings.
    """
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise GenerationError(f"field {field_name!r} is not valid JSON: {raw[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise GenerationError(f"field {field_name!r} must be a JSON object")
    return parsed


def parse_json_value_field(raw: str, field_name: str) -> Any:
    """Parse any JSON value transported through a closed structured-output schema."""

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"field {field_name!r} is not valid JSON: {raw[:200]!r}") from exc
