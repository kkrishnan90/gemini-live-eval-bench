"""Judge client core (spec §9.8.4, Appendix C; task 6.1).

A judge is a pinned tuple ``{model id, prompt hash, response schema}`` —
any change to any element requires re-calibration (§9.8). This module gives
that tuple a runtime shape:

- :class:`JudgeSpec` — the pinned identity. ``prompt_hash`` is the sha256 of
  the raw prompt-file bytes, recorded in trial metadata by callers.
- :class:`Judge` — a thin async wrapper over ``generate_content`` with
  structured JSON output, temperature 0, transient-error retries and one
  "return ONLY valid JSON" re-ask on parse failure.

Clients are **injected, never constructed here** (findings.md: text/judge
models resolve on the GLOBAL Vertex endpoint; the caller owns client
construction and endpoint choice). Anything exposing
``client.aio.models.generate_content`` with the google-genai response shape
works, so unit tests stay offline.

Audio (LALM) judging: ``Judge.judge`` accepts ``audio=[(bytes, mime), ...]``;
each becomes an ``inline_data`` part placed **before** the text content, so
the model listens first and then reads the evaluation request.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from google.genai import errors, types

#: HTTP-ish status codes treated as transient (retry-worthy).
TRANSIENT_CODES = frozenset({408, 429, 500, 502, 503, 504, 1006})

#: Appended to the user text on the single parse-failure re-ask.
REASK_SUFFIX = "Return ONLY valid JSON per the schema."

#: Default user-turn text; the rendered prompt is the system instruction.
DEFAULT_REQUEST_TEXT = "Perform the evaluation now and respond with JSON per the schema."


class JudgePromptError(ValueError):
    """Prompt template could not be rendered (missing/unfilled placeholders)."""


class JudgeParseError(RuntimeError):
    """The model never produced schema-valid JSON (after the re-ask)."""


@dataclass(frozen=True)
class JudgeSpec:
    """Pinned judge identity: model + versioned prompt + output schema."""

    name: str
    model_id: str
    prompt_file: str | Path
    response_schema: dict[str, Any]
    temperature: float = 0.0

    @cached_property
    def prompt_path(self) -> Path:
        return Path(self.prompt_file)

    @cached_property
    def prompt_text(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8")

    @cached_property
    def prompt_hash(self) -> str:
        """sha256 hex digest of the raw prompt file bytes (§9.8.4 pin)."""
        return hashlib.sha256(self.prompt_path.read_bytes()).hexdigest()

    def render(self, **template_vars: Any) -> str:
        """Render the prompt via ``str.format``-style ``{placeholders}``.

        Raises :class:`JudgePromptError` on a missing template variable.
        Braces inside inserted JSON/trace values are data, not placeholders,
        so the rendered output must never be parsed as a second template.
        """
        try:
            rendered = self.prompt_text.format(**template_vars)
        except (KeyError, IndexError) as exc:
            raise JudgePromptError(
                f"judge {self.name!r}: missing template variable {exc} "
                f"for prompt {self.prompt_path.name}"
            ) from exc
        return rendered


@dataclass
class JudgeResult:
    """One judge verdict plus everything needed for audit/drill-down."""

    parsed: dict[str, Any]
    rationale_first: bool
    raw_text: str
    model_id: str
    prompt_hash: str
    usage: dict[str, int] = field(default_factory=dict)


class Judge:
    """Async judge runner: rendered prompt as system instruction, JSON out.

    Retry policy: up to 2 retries on transient API errors (codes in
    :data:`TRANSIENT_CODES`, plus connection/timeout errors), then 1 re-ask
    appending :data:`REASK_SUFFIX` if the reply is not valid JSON or omits a
    schema-required top-level field.
    """

    def __init__(
        self,
        genai_client: Any,
        spec: JudgeSpec,
        *,
        max_transient_retries: int = 2,
        retry_base_delay: float = 1.0,
    ) -> None:
        self._client = genai_client
        self.spec = spec
        self._max_transient_retries = max_transient_retries
        self._retry_base_delay = retry_base_delay
        self._last_usage: dict[str, int] = {}

    async def judge(
        self,
        *,
        audio: list[tuple[bytes, str]] | None = None,
        request_text: str = DEFAULT_REQUEST_TEXT,
        **template_vars: Any,
    ) -> JudgeResult:
        """Run one evaluation; returns the parsed verdict.

        ``audio``: optional ``[(pcm_or_wav_bytes, mime_type), ...]`` attached
        as ``inline_data`` parts *before* the text part (LALM judges listen).
        ``template_vars`` fill the prompt's ``{placeholders}``.
        """
        system_instruction = self.spec.render(**template_vars)

        raw_text = await self._generate(system_instruction, request_text, audio)
        parsed = self._parse_verdict(raw_text)
        if parsed is None:
            # One re-ask, per task 6.1: nudge the model back onto the schema.
            raw_text = await self._generate(
                system_instruction, f"{request_text}\n\n{REASK_SUFFIX}", audio
            )
            parsed = self._parse_verdict(raw_text)
            if parsed is None:
                raise JudgeParseError(
                    f"judge {self.spec.name!r} returned unparseable or schema-incomplete "
                    f"JSON twice: {raw_text[:200]!r}"
                )

        return JudgeResult(
            parsed=parsed,
            rationale_first=self._is_rationale_first(parsed),
            raw_text=raw_text,
            model_id=self.spec.model_id,
            prompt_hash=self.spec.prompt_hash,
            usage=self._last_usage,
        )

    # ------------------------------------------------------------- internals

    def _parse_verdict(self, raw_text: str) -> dict[str, Any] | None:
        """Parse the reply; ``None`` on invalid JSON *or* missing required keys.

        A verdict that omits a schema-required top-level field (e.g. the
        ``rating``) is a parse failure, not a worst-score default: returning
        ``None`` here routes it through the same re-ask/:class:`JudgeParseError`
        path as unparseable JSON.
        """
        parsed = _try_parse_json(raw_text)
        if parsed is None:
            return None
        required = self.spec.response_schema.get("required", [])
        if any(key not in parsed for key in required):
            return None
        return parsed

    def _is_rationale_first(self, parsed: dict[str, Any]) -> bool:
        """True iff the verdict leads with the schema's rationale field.

        All bench schemas put the analysis/rationale property first
        (Appendix C: rationale-first ordering); this checks the model
        actually honored it in the emitted key order.
        """
        props = list(self.spec.response_schema.get("properties", {}))
        keys = list(parsed)
        return bool(props) and bool(keys) and keys[0] == props[0]

    async def _generate(
        self,
        system_instruction: str,
        request_text: str,
        audio: list[tuple[bytes, str]] | None,
    ) -> str:
        parts: list[types.Part] = []
        for data, mime in audio or []:
            parts.append(types.Part(inline_data=types.Blob(data=data, mime_type=mime)))
        parts.append(types.Part(text=request_text))
        contents = [types.Content(role="user", parts=parts)]

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.spec.temperature,
            response_mime_type="application/json",
            response_schema=self.spec.response_schema,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.HIGH,
            ),
        )

        attempt = 0
        while True:
            try:
                response = await self._client.aio.models.generate_content(
                    model=self.spec.model_id, contents=contents, config=config
                )
                break
            except (errors.APIError, ConnectionError, TimeoutError) as exc:
                if not _is_transient(exc) or attempt >= self._max_transient_retries:
                    raise
                await asyncio.sleep(self._retry_base_delay * (2**attempt))
                attempt += 1

        self._last_usage = _extract_usage(response)
        return _extract_text(response)


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, ConnectionError | TimeoutError | asyncio.TimeoutError):
        return True
    code = getattr(exc, "code", None)
    return code in TRANSIENT_CODES


def _try_parse_json(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if text:
        return text
    chunks: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "text", None):
                chunks.append(part.text)
    return "".join(chunks)


def _extract_usage(response: Any) -> dict[str, int]:
    meta = getattr(response, "usage_metadata", None)
    usage: dict[str, int] = {}
    for key in ("prompt_token_count", "candidates_token_count", "total_token_count"):
        value = getattr(meta, key, None)
        if isinstance(value, int):
            usage[key] = value
    return usage
