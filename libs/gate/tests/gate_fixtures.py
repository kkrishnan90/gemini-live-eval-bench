"""Shared fixtures: synthetic trial artifacts + fake judges (no network)."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from eval_schemas import Scenario

SAMPLE_RATE = 16_000


def make_user_wav(path: Path, duration_ms: float = 12_000.0) -> None:
    """Mono 16 kHz 16-bit WAV whose sample *i* encodes ``i & 0x7FFF``.

    Slices are therefore position-verifiable: the first sample of a slice
    starting at t ms must equal ``round(t/1000*rate) & 0x7FFF``.
    """
    n = round(duration_ms / 1000.0 * SAMPLE_RATE)
    frames = b"".join((i & 0x7FFF).to_bytes(2, "little") for i in range(n))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(frames)


def default_bus_events() -> list[dict[str, Any]]:
    """Two real user turns + one noise-only segment (no intended text)."""
    return [
        {
            "timestamp_ms": 100.0,
            "type": "user_speech",
            "speaker": "user",
            "turn": 1,
            "text": "Hello, my code is QF7HK2.",
        },
        {"timestamp_ms": 1000.0, "type": "user_speech_start", "turn_index": 1},
        {"timestamp_ms": 3000.0, "type": "user_speech_end", "cancelled": False, "turn_index": 1},
        {"timestamp_ms": 3500.0, "type": "agent_speech_start", "turn_hint": 1},
        {
            "timestamp_ms": 5000.0,
            "type": "agent_speech_end",
            "duration_ms": 1500.0,
            "starved_ms": 0.0,
        },
        {
            "timestamp_ms": 5100.0,
            "type": "user_speech",
            "speaker": "user",
            "turn": 2,
            "text": "Move me to flight FL200 please.",
        },
        {"timestamp_ms": 6000.0, "type": "user_speech_start", "turn_index": 2},
        {"timestamp_ms": 8500.0, "type": "user_speech_end", "cancelled": False, "turn_index": 2},
        {"timestamp_ms": 8600.0, "type": "agent_speech_start", "turn_hint": 2},
        {
            "timestamp_ms": 9500.0,
            "type": "agent_speech_end",
            "duration_ms": 900.0,
            "starved_ms": 0.0,
        },
        # noise-only user segment: no user_speech intended text for turn 3
        {"timestamp_ms": 10_000.0, "type": "user_speech_start", "turn_index": 3},
        {"timestamp_ms": 10_400.0, "type": "user_speech_end", "cancelled": False, "turn_index": 3},
    ]


def default_audit_events() -> list[dict[str, Any]]:
    return [
        {
            "timestamp_ms": 3400.0,
            "type": "input_transcription",
            "turn": 0,
            "text": "Hello, my code is QF7HK2.",
            "finished": True,
        },
        {
            "timestamp_ms": 3450.0,
            "type": "output_transcription",
            "turn": 0,
            "text": "Thanks, you are verified.",
            "finished": True,
        },
        {
            "timestamp_ms": 8550.0,
            "type": "input_transcription",
            "turn": 1,
            "text": "Move me to flight FL200 please.",
            "finished": True,
        },
        {
            "timestamp_ms": 8590.0,
            "type": "output_transcription",
            "turn": 1,
            "text": "Done, you are on FL200.",
            "finished": True,
        },
    ]


def write_artifacts(
    artifacts_dir: Path,
    *,
    end_reason: str = "goal_resolved",
    bus_events: list[dict[str, Any]] | None = None,
    audit_events: list[dict[str, Any]] | None = None,
    wav_duration_ms: float = 12_000.0,
) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bus = bus_events if bus_events is not None else default_bus_events()
    audit = audit_events if audit_events is not None else default_audit_events()
    (artifacts_dir / "trial_result.json").write_text(
        json.dumps({"trial_id": artifacts_dir.name, "end_reason": end_reason})
    )
    (artifacts_dir / "bus_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in bus))
    (artifacts_dir / "audit_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in audit))
    make_user_wav(artifacts_dir / "user.wav", wav_duration_ms)
    return artifacts_dir


class FakeBFJudge:
    """Behavioral-fidelity fake: scripted flags, records calls."""

    def __init__(self, flags: dict[str, bool] | None = None) -> None:
        self.flags = flags or {}
        self.calls: list[dict[str, Any]] = []

    async def judge(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            flags=dict(self.flags),
            overall_valid=not any(self.flags.values()),
            rationale="fake rationale",
        )


class FakeUSFJudge:
    """Speech-fidelity fake: scripted per-turn ratings, records turns."""

    def __init__(self, ratings: list[int] | None = None) -> None:
        self.ratings = ratings
        self.calls: list[list[tuple[str, list[tuple[bytes, str]]]]] = []

    async def judge_turns(self, turns: list[Any]) -> SimpleNamespace:
        self.calls.append(turns)
        ratings = self.ratings if self.ratings is not None else [3] * len(turns)
        per_turn = [SimpleNamespace(rating=r, entity_issues=[], analysis="fake") for r in ratings]
        return SimpleNamespace(per_turn=per_turn, min_rating=min(ratings, default=3))


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        scenario_id="scn-1",
        domain="airline",
        intent_type="single",
        user_goal="Change booking QF7HK2 to flight FL200.",
        persona_id="persona-default",
    )
