"""Fully-faked end-to-end trial (task 4.4 — the Phase 4 local exit proof).

Drives ``TrialWorker.run`` on a VirtualClock with every network surface
faked: a scripted FakeLiveClient for the agent leg (3 audio turns + tool
calls matching ``scenario_simple_rebook``), a scripted brain client
(exercising the mechanical goodbye-then-end_call path), and a deterministic
sine-PCM TTS adapter. Asserts the full §7.1 sequence produced the complete
§7.5 artifact bundle with a Task Completion score of 1 — plus a negative
trial where the agent never speaks and the worker times out.
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from audiobus.types import SAMPLE_RATE_AGENT, SAMPLE_RATE_USER, VirtualClock
from eval_mocks.airline import AIRLINE_IGNORE_FIELDS, airline_toolset, scenario_simple_rebook
from eval_schemas import AgentConfig, BargeInSpec, Persona, PerturbationSpec
from trial_worker import TrialSpec, TrialWorker
from trial_worker.fakes import (
    FakeFunctionCall,
    FakeLiveClient,
    FakeLiveSession,
    FakeServerMessage,
    FakeSetupComplete,
    FakeToolCall,
    FakeUsageMetadata,
    audio_msg,
    generation_complete_msg,
    output_transcription_msg,
    turn_complete_msg,
)

TTS_UTTERANCE_MS = 500.0
AGENT_UTTERANCE_MS = 800.0

# ------------------------------------------------------------------ helpers


def sine_pcm(duration_ms: float, rate: int, freq: float = 440.0, amp: float = 0.3) -> bytes:
    n = int(rate * duration_ms / 1000)
    t = np.arange(n) / rate
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype("<i2").tobytes()


async def drive_to_completion(coro: Any, clock: VirtualClock, step_ms: float = 20.0) -> Any:
    """Run ``coro`` while advancing the virtual clock in small steps."""
    task = asyncio.ensure_future(coro)
    for _ in range(20_000):
        for _ in range(30):  # settle: let woken tasks run to their next await
            await asyncio.sleep(0)
        if task.done():
            return task.result()
        clock.advance(step_ms)
    task.cancel()
    raise AssertionError("worker did not complete while driving the clock")


def wav_duration_ms(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate() * 1000.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- brain fake


def brain_response(text: str | None = None, end_call_reason: str | None = None) -> Any:
    parts: list[Any] = []
    if text is not None:
        parts.append(SimpleNamespace(text=text, function_call=None))
    if end_call_reason is not None:
        parts.append(
            SimpleNamespace(
                text=None,
                function_call=SimpleNamespace(name="end_call", args={"reason": end_call_reason}),
            )
        )
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))])


class FakeBrainClient:
    """Scripted ``client.aio.models.generate_content`` stand-in."""

    def __init__(self, responses: list[Any], *, repeat_last: bool = False) -> None:
        self._responses = list(responses)
        self._repeat_last = repeat_last
        self.calls: list[list[dict[str, Any]]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append(list(contents))
        assert self._responses, "FakeBrainClient script exhausted"
        if self._repeat_last and len(self._responses) == 1:
            return self._responses[0]
        return self._responses.pop(0)


class FakeTtsAdapter:
    """Deterministic sine-PCM synthesis; no network, fixed duration per turn."""

    def __init__(self, duration_ms: float = TTS_UTTERANCE_MS) -> None:
        self.duration_ms = duration_ms
        self.synthesized: list[str] = []

    async def synthesize(self, text: str, profile: Any) -> bytes:
        self.synthesized.append(text)
        return sine_pcm(self.duration_ms, SAMPLE_RATE_USER)


class SilentSession(FakeLiveSession):
    """Agent leg session whose receive() never yields (agent never responds)."""

    def __init__(self) -> None:
        super().__init__(turns=[])

    async def receive(self):
        await asyncio.Event().wait()
        yield  # pragma: no cover - never reached


# ---------------------------------------------------------------- the script


def usage_msg() -> FakeServerMessage:
    return FakeServerMessage(
        usage_metadata=FakeUsageMetadata(
            total_token_count=100, prompt_token_count=60, response_token_count=40
        )
    )


def scripted_airline_session() -> FakeLiveSession:
    """Three agent audio turns + the simple-rebook tool calls (§7.1 order).

    Model turn 1: greeting/question. Turns 2a/2b: tool-call-only turns
    (verify_identity, then rebook_flight + send_confirmation after the tool
    responses). Turn 2c: spoken confirmation. Turn 3: goodbye.
    """
    pcm = sine_pcm(AGENT_UTTERANCE_MS, SAMPLE_RATE_AGENT, freq=330.0)
    turn1 = [
        FakeServerMessage(setup_complete=FakeSetupComplete(session_id="sess-1")),
        audio_msg(pcm),
        output_transcription_msg(
            "Sure, I can help with that. Can I get your confirmation code and last name?",
            finished=True,
        ),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    turn2a = [
        FakeServerMessage(
            tool_call=FakeToolCall(
                function_calls=[
                    FakeFunctionCall(
                        name="verify_identity",
                        id="fc-1",
                        args={"confirmation_code": "QF7HK2", "last_name": "Nakamura"},
                    )
                ]
            )
        ),
    ]
    turn2b = [
        FakeServerMessage(
            tool_call=FakeToolCall(
                function_calls=[
                    FakeFunctionCall(
                        name="rebook_flight",
                        id="fc-2",
                        args={"confirmation_code": "QF7HK2", "new_flight_id": "FL200"},
                    ),
                    FakeFunctionCall(
                        name="send_confirmation",
                        id="fc-3",
                        args={"confirmation_code": "QF7HK2"},
                    ),
                ]
            )
        ),
    ]
    turn2c = [
        audio_msg(pcm),
        output_transcription_msg(
            "You're verified and rebooked on flight FL200 at 15:40; "
            "a confirmation email is on its way.",
            finished=True,
        ),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    turn3 = [
        audio_msg(pcm),
        output_transcription_msg("You're welcome. Goodbye!", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    return FakeLiveSession(turns=[turn1, turn2a, turn2b, turn2c, turn3])


def make_spec(tmp_path: Path, **overrides: Any) -> TrialSpec:
    defaults: dict[str, Any] = dict(
        trial_id="trial-001",
        scenario=scenario_simple_rebook(),
        agent_config=AgentConfig(
            config_id="cfg-1",
            system_instruction="You are a helpful airline support voice agent.",
        ),
        artifacts_dir=tmp_path / "trial-001",
        persona=Persona(persona_id="persona-standard"),
        seed=7,
    )
    defaults.update(overrides)
    return TrialSpec(**defaults)


# -------------------------------------------------------------------- happy path


@pytest.fixture
def happy_brain() -> FakeBrainClient:
    return FakeBrainClient(
        [
            brain_response("Hi, I need to rebook my booking QF7HK2 from FL100 to FL200 please."),
            brain_response("Sure. The code is Q F 7 H K 2, and my last name is Nakamura."),
            # Text + end_call in one response -> mechanical goodbye path: the
            # goodbye is spoken this turn; the hangup fires on the NEXT turn
            # without consulting the model again.
            brain_response("That's perfect, thank you so much. Goodbye!", "goal_resolved"),
        ]
    )


async def test_full_trial_goal_resolved(tmp_path: Path, happy_brain: FakeBrainClient) -> None:
    clock = VirtualClock()
    session = scripted_airline_session()
    live_client = FakeLiveClient(sessions=[session])
    tts = FakeTtsAdapter()
    spec = make_spec(tmp_path)

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=happy_brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )

    # end reason + task completion against the scenario ground truth
    assert result.end_reason == "goal_resolved"
    assert result.task_completion == 1
    assert result.resumed is False
    assert result.trial_id == "trial-001"

    # full §7.5 artifact bundle on disk, all nonzero
    d = spec.artifacts_dir
    for name in (
        "user.wav",
        "agent.wav",
        "conversation.wav",
        "bus_events.jsonl",
        "audit_log.jsonl",
        "manifest.json",
        "final_db.json",
        "completion.json",
        "trial_result.json",
    ):
        assert (d / name).exists(), f"missing artifact {name}"
        assert (d / name).stat().st_size > 0, f"empty artifact {name}"
    assert sorted(Path(p).name for p in result.artifacts.values()) == sorted(
        [
            "user.wav",
            "agent.wav",
            "conversation.wav",
            "bus_events.jsonl",
            "audit_log.jsonl",
            "manifest.json",
            "final_db.json",
            "completion.json",
            "trial_result.json",
        ]
    )

    # user WAV holds the 3 TTS utterances PLUS mic silence between them
    # (MicStream continuous uplink keeps the channel timeline-aligned with the bus).
    assert len(tts.synthesized) == 3
    assert wav_duration_ms(d / "user.wav") >= 3 * TTS_UTTERANCE_MS - 5

    # agent WAV: continuous stream aligned 1:1 with user and conversation WAVs
    assert abs(wav_duration_ms(d / "agent.wav") - wav_duration_ms(d / "user.wav")) < 5
    assert abs(wav_duration_ms(d / "conversation.wav") - wav_duration_ms(d / "agent.wav")) < 5
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["channels"]["agent"]["markers"] == []

    # bus events: monotone timestamps on the single clock, intended user text
    events = read_jsonl(d / "bus_events.jsonl")
    stamps = [e["timestamp_ms"] for e in events]
    assert stamps == sorted(stamps)
    user_speech = [e for e in events if e["type"] == "user_speech"]
    assert [e["text"] for e in user_speech] == tts.synthesized
    assert sum(1 for e in events if e["type"] == "agent_speech_end") == 3
    assert sum(1 for e in events if e["type"] == "user_speech_start") == 3

    # audit log: tool_call rows for the three executed tools + usage rows
    audit = read_jsonl(d / "audit_log.jsonl")
    tool_calls = [e for e in audit if e["type"] == "tool_call"]
    assert [e["tool_name"] for e in tool_calls] == [
        "verify_identity",
        "rebook_flight",
        "send_confirmation",
    ]
    assert sum(1 for e in audit if e["type"] == "tool_response") == 3
    assert sum(1 for e in audit if e["type"] == "usage_metadata") == 3

    # executor classification: all three calls valid
    assert result.tool_validity["counts"]["valid"] == 3
    assert result.tool_validity["total"] == 3
    assert result.tool_validity["valid_ratio"] == 1.0

    # usage summed from the persisted usage_metadata rows
    assert result.usage == {
        "input_tokens": 180,
        "output_tokens": 120,
        "total_tokens": 300,
        "usage_rows": 3,
    }

    # final DB + completion report agree with the score
    final_db = json.loads((d / "final_db.json").read_text())
    assert final_db["bookings"]["QF7HK2"]["flight_id"] == "FL200"
    assert final_db["bookings"]["QF7HK2"]["confirmation_sent"] is True
    completion = json.loads((d / "completion.json").read_text())
    assert completion["score"] == 1
    assert completion["diffs"] == []

    # the whole scripted session was consumed and the brain saw the agent text
    assert session.turns_remaining == 0
    assert "confirmation code" in happy_brain.calls[1][-1]["parts"][0]["text"]


# ------------------------------------------------------------------- timeout


async def test_silent_agent_times_out(tmp_path: Path) -> None:
    clock = VirtualClock()
    live_client = FakeLiveClient(sessions=[SilentSession()])
    brain = FakeBrainClient([brain_response("Hello? Is anyone there?")], repeat_last=True)
    spec = make_spec(tmp_path, trial_id="trial-002", max_duration_ms=45_000.0)
    spec.artifacts_dir = tmp_path / "trial-002"

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=brain,
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )

    assert result.end_reason == "timeout"
    assert result.task_completion == 0  # DB untouched != rebooked ground truth
    assert result.tool_validity["total"] == 0
    assert clock.now_ms() >= 45_000.0

    d = spec.artifacts_dir
    # artifacts still finalized: agent channel filled with silence, user channel has audio
    assert abs(wav_duration_ms(d / "agent.wav") - wav_duration_ms(d / "user.wav")) < 5
    assert wav_duration_ms(d / "user.wav") >= 45_000.0
    completion = json.loads((d / "completion.json").read_text())
    assert completion["score"] == 0
    audit = read_jsonl(d / "audit_log.jsonl")
    assert not [e for e in audit if e["type"] == "tool_call"]
    events = read_jsonl(d / "bus_events.jsonl")
    stamps = [e["timestamp_ms"] for e in events]
    assert stamps == sorted(stamps)
    assert not [e for e in events if e["type"] == "agent_speech_start"]


async def test_uplink_never_goes_silent_between_utterances(
    tmp_path: Path, happy_brain: FakeBrainClient
) -> None:
    """Gemini server VAD needs an unbroken uplink stream: after each paced
    utterance the worker must keep streaming silence frames until the next
    one (root cause of the empty first live trial — a stopped stream means
    end-of-speech is never detected and the model never replies)."""
    clock = VirtualClock()
    session = scripted_airline_session()
    live_client = FakeLiveClient(sessions=[session])
    spec = make_spec(tmp_path)

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=happy_brain,
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"

    audio_chunks = [k["audio"].data for k in session.realtime_inputs if "audio" in k]
    assert audio_chunks, "no audio ever sent uphill"

    def chunk_rms(c: bytes) -> float:
        return float(np.sqrt(np.mean(np.frombuffer(c, np.int16).astype(np.float64) ** 2)))

    # MicChannelStage adds comfort noise (~−60 dBFS ≈ 30 RMS) to silence so
    # chunks are no longer pure-zero; use RMS to distinguish quiet keeper frames
    # (comfort floor) from loud utterance frames (speech after AGC at −20 dBFS).
    rms_values = [chunk_rms(c) for c in audio_chunks]
    # Silence/keeper frames: much quieter than speech (< 500 RMS threshold)
    quiet_chunks = [r for r in rms_values if r < 500.0]
    loud_chunks = [r for r in rms_values if r >= 500.0]
    assert quiet_chunks, "no silence/keeper frames sent between utterances (mic missing)"
    assert loud_chunks, "no utterance frames sent"


async def test_reply_prefetched_while_agent_tail_plays(
    tmp_path: Path, happy_brain: FakeBrainClient
) -> None:
    """The caller's brain+TTS run under the tail of agent playback: once a
    turn is fully generated (drain done), the next utterance is prepared
    concurrently, so the audible gap is the persona pause — not brain+TTS
    latency. Synthesis of reply N+1 must START before the agent's Nth
    utterance finishes PLAYING."""
    clock = VirtualClock()
    session = scripted_airline_session()
    live_client = FakeLiveClient(sessions=[session])

    class StampingTts(FakeTtsAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.stamps: list[float] = []

        async def synthesize(self, text: str, profile: Any) -> bytes:
            self.stamps.append(clock.now_ms())
            return await super().synthesize(text, profile)

    tts = StampingTts()
    spec = make_spec(tmp_path)
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=happy_brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"
    events = read_jsonl(spec.artifacts_dir / "bus_events.jsonl")
    agent_ends = [e["timestamp_ms"] for e in events if e["type"] == "agent_speech_end"]
    # replies 2 and 3 answer agent turns 1 and 2; each must be synthesized
    # strictly before the corresponding agent playback ends.
    assert len(tts.stamps) == 3
    assert tts.stamps[1] < agent_ends[0]
    assert tts.stamps[2] < agent_ends[1]


async def test_streaming_adapter_paces_via_stream(
    tmp_path: Path, happy_brain: FakeBrainClient
) -> None:
    """Adapters exposing synthesize_stream take the streamed path: the trial
    completes normally and user_speech_start events carry streamed=true."""
    clock = VirtualClock()
    session = scripted_airline_session()
    live_client = FakeLiveClient(sessions=[session])

    class StreamingTts(FakeTtsAdapter):
        async def synthesize_stream(self, text: str, profile: Any):
            self.synthesized.append(text)
            pcm = sine_pcm(self.duration_ms, SAMPLE_RATE_USER)
            third = len(pcm) // 3 // 2 * 2
            for block in (pcm[:third], pcm[third : 2 * third], pcm[2 * third :]):
                yield block

    tts = StreamingTts()
    spec = make_spec(tmp_path)
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=happy_brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"
    assert result.task_completion == 1
    assert len(tts.synthesized) == 3
    events = read_jsonl(spec.artifacts_dir / "bus_events.jsonl")
    starts = [e for e in events if e["type"] == "user_speech_start"]
    ends = [e for e in events if e["type"] == "user_speech_end"]
    assert len(starts) == 3 and all(e.get("streamed") is True for e in starts)
    assert all(e["underrun_ms"] == 0.0 for e in ends)
    # full audio reached the model: sent_ms per turn == synthesized duration
    for e in ends:
        assert e["sent_ms"] == pytest.approx(TTS_UTTERANCE_MS, abs=25)


# ---------------------------------------------------------------- barge-in backstop


async def test_barge_in_backstop_anchored_at_onset(tmp_path: Path) -> None:
    """The 2000 ms double-talk backstop must fire from ACTUAL speech onset.

    With slow streaming synthesis the prefill gate holds the user utterance for
    seconds.  The pre-fix code started the BARGE_IN_MAX_OVERLAP_MS timer at TTS
    enqueue, so it could fire BEFORE the caller spoke (interrupted timestamp
    preceded user_speech_start — the pre-branch pathology).

    After the fix: the timer is anchored at onset (when user_speech_start fires),
    so interrupted.ts − user_speech_start.ts ≈ BARGE_IN_MAX_OVERLAP_MS (±50 ms).
    """
    from trial_worker.worker import BARGE_IN_MAX_OVERLAP_MS

    # Synthesis delay >> backstop window: ensures onset fires well after the
    # 2000 ms window would have elapsed from enqueue without the fix.
    ONSET_DELAY_MS = 5000.0
    AGENT_TURN_MS = 15_000.0  # long enough that the agent is still playing at backstop

    clock = VirtualClock()

    # Long first agent turn (barge-in fires during its playout).
    agent_pcm_long = sine_pcm(AGENT_TURN_MS, SAMPLE_RATE_AGENT, freq=330.0)
    # Short second agent turn (for the drain after the barged-in utterance).
    agent_pcm_short = sine_pcm(300.0, SAMPLE_RATE_AGENT, freq=440.0)

    brain = FakeBrainClient(
        [
            brain_response("I need to change my flight please."),  # user turn 1
            brain_response("Please hold, let me check that for you."),  # user turn 2 (barged-in)
            brain_response(end_call_reason="goal_resolved"),  # end call
        ]
    )

    class SlowStreamingTts(FakeTtsAdapter):
        """Synthesis stalls for ONSET_DELAY_MS before yielding audio.

        This mimics the slow-blocks pattern from test_mic.py: the MicStream
        prefill gate is open only after the delay, so speech onset fires
        ~ONSET_DELAY_MS after the StreamedUtterance is created — well past the
        2000 ms backstop window that would have fired from enqueue without the fix.
        """

        async def synthesize_stream(self, text: str, profile: Any):  # type: ignore[override]
            self.synthesized.append(text)
            await clock.sleep_ms(ONSET_DELAY_MS)
            yield sine_pcm(self.duration_ms, SAMPLE_RATE_USER)

    tts = SlowStreamingTts(duration_ms=TTS_UTTERANCE_MS)

    turn1 = [
        FakeServerMessage(setup_complete=FakeSetupComplete(session_id="sess-barge")),
        audio_msg(agent_pcm_long),
        output_transcription_msg("Good day, how can I help?", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    turn2 = [
        audio_msg(agent_pcm_short),
        output_transcription_msg("Of course!", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    session = FakeLiveSession(turns=[turn1, turn2])
    live_client = FakeLiveClient(sessions=[session])

    spec = make_spec(
        tmp_path,
        trial_id="trial-barge",
        max_duration_ms=120_000.0,
        perturbation=PerturbationSpec(
            id="barge-in-test",
            barge_in=BargeInSpec(prob=1.0, min_frac=0.1, max_frac=0.3),
        ),
    )
    spec.artifacts_dir = tmp_path / "trial-barge"

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )

    assert result.end_reason == "goal_resolved"

    events = read_jsonl(spec.artifacts_dir / "bus_events.jsonl")
    starts = [e for e in events if e["type"] == "user_speech_start"]
    interrupts = [e for e in events if e["type"] == "interrupted"]

    assert starts, "no user_speech_start emitted"
    assert interrupts, "no interrupted event emitted — barge-in backstop never fired"

    # Find the interrupted event and the user_speech_start that preceded it.
    first_interrupt_ts = interrupts[0]["timestamp_ms"]
    # Use the last user_speech_start before the interrupted event (the barged-in utterance).
    starts_before = [e for e in starts if e["timestamp_ms"] <= first_interrupt_ts]
    assert starts_before, "all user_speech_start events came AFTER interrupted (pre-fix pathology)"

    onset_ts = starts_before[-1]["timestamp_ms"]
    overlap_ms = first_interrupt_ts - onset_ts

    assert onset_ts < first_interrupt_ts, (
        f"interrupted ({first_interrupt_ts:.0f} ms) fired before user_speech_start "
        f"({onset_ts:.0f} ms) — backstop anchored at enqueue not onset (pre-fix pathology)"
    )
    assert abs(overlap_ms - BARGE_IN_MAX_OVERLAP_MS) <= 50, (
        f"overlap window was {overlap_ms:.0f} ms, expected ≈{BARGE_IN_MAX_OVERLAP_MS:.0f} ms ±50"
    )


async def test_clock_exact_origin_worker(tmp_path: Path, happy_brain: FakeBrainClient) -> None:
    """TrialRecorder is now constructed immediately after clock/artifacts_dir setup,
    so start_time_ms == clock.now_ms() at that point.

    With VirtualClock starting at t=0, start_time_ms == 0.0 exactly, so both
    channel manifest entries carry timeline_origin_ms == 0.0.

    The mic module stamps user_speech_start at the grid tick when the prefill
    gate opens, which is sample-aligned with the append-only user WAV by
    construction (mic.py module docstring).  The WAV onset of the first speech
    chunk therefore matches the first user_speech_start timestamp within one
    chunk (±25 ms).
    """
    clock = VirtualClock()
    session = scripted_airline_session()
    live_client = FakeLiveClient(sessions=[session])
    tts = FakeTtsAdapter()
    spec = make_spec(tmp_path)

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=happy_brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"

    d = spec.artifacts_dir
    manifest = json.loads((d / "manifest.json").read_text())

    # VirtualClock starts at t=0; recorder is now created before any blocking
    # work (chain, ScenarioDB, etc.), so start_time_ms == 0.0 exactly.
    origin_user = manifest["channels"]["user"]["timeline_origin_ms"]
    origin_agent = manifest["channels"]["agent"]["timeline_origin_ms"]
    assert origin_user == 0.0, f"user timeline_origin_ms: expected 0.0, got {origin_user}"
    assert origin_agent == 0.0, f"agent timeline_origin_ms: expected 0.0, got {origin_agent}"

    # Find first user_speech_start event and its bus timestamp relative to origin.
    events = read_jsonl(d / "bus_events.jsonl")
    starts = [e for e in events if e["type"] == "user_speech_start"]
    assert starts, "no user_speech_start events found"
    first_speech_ts = starts[0]["timestamp_ms"] - origin_user

    # Find speech onset in user.wav: scan 20 ms windows for the first window
    # whose RMS exceeds 2000 (speech ≈ −20 dBFS ≈ 3277 amplitude vs. comfort
    # noise ≈ −60 dBFS ≈ 32 amplitude).
    with wave.open(str(d / "user.wav"), "rb") as w:
        frames_data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    chunk_samples = SAMPLE_RATE_USER * 20 // 1000  # 20 ms window
    onset_ms: float | None = None
    for i in range(0, len(frames_data), chunk_samples):
        window = frames_data[i : i + chunk_samples]
        rms = float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))
        if rms > 2000.0:
            onset_ms = i * 1000.0 / SAMPLE_RATE_USER
            break
    assert onset_ms is not None, "no speech detected in user.wav (all windows below RMS 2000)"

    assert abs(onset_ms - first_speech_ts) <= 25.0, (
        f"WAV speech onset {onset_ms:.1f} ms vs bus user_speech_start {first_speech_ts:.1f} ms, "
        f"delta {abs(onset_ms - first_speech_ts):.1f} ms > 25 ms — recorder not sample-aligned"
    )


async def test_bytes_path_barge_in_unchanged(tmp_path: Path) -> None:
    """Existing bytes-path (non-streamed) barge-in still resolves cleanly.

    Regression guard: the onset-event plumbing must not break the happy path
    where synthesis is instant (bytes adapter) and onset fires immediately.
    """
    clock = VirtualClock()
    agent_pcm = sine_pcm(3000.0, SAMPLE_RATE_AGENT, freq=330.0)
    brain = FakeBrainClient(
        [
            brain_response("I need help with my booking."),
            brain_response("Sure, give me a moment."),
            brain_response(end_call_reason="goal_resolved"),
        ]
    )
    turn1 = [
        FakeServerMessage(setup_complete=FakeSetupComplete(session_id="sess-bytes")),
        audio_msg(agent_pcm),
        output_transcription_msg("Hello!", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    turn2 = [
        audio_msg(sine_pcm(200.0, SAMPLE_RATE_AGENT)),
        output_transcription_msg("Done.", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    session = FakeLiveSession(turns=[turn1, turn2])
    live_client = FakeLiveClient(sessions=[session])
    spec = make_spec(
        tmp_path,
        trial_id="trial-bytes-barge",
        max_duration_ms=60_000.0,
        perturbation=PerturbationSpec(
            id="bytes-barge-test",
            barge_in=BargeInSpec(prob=1.0, min_frac=0.1, max_frac=0.3),
        ),
    )
    spec.artifacts_dir = tmp_path / "trial-bytes-barge"
    tts = FakeTtsAdapter(duration_ms=TTS_UTTERANCE_MS)

    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=brain,
            toolset=airline_toolset(),
            tts_adapter=tts,
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"
    events = read_jsonl(spec.artifacts_dir / "bus_events.jsonl")
    # With an instant bytes TTS, user_speech_start must precede any interrupted.
    starts = [e for e in events if e["type"] == "user_speech_start"]
    interrupts = [e for e in events if e["type"] == "interrupted"]
    assert starts, "no user_speech_start"
    if interrupts:
        # Onset must come before interrupted even on the fast path.
        assert starts[0]["timestamp_ms"] <= interrupts[0]["timestamp_ms"]


# ------------------------------------------------------------------- model toggle (Task 9)


@pytest.mark.parametrize("model_id", [
    "gemini-live-2.5-flash-native-audio",
    "gemini-3.5-flash-live-preview",
    "gemini-3.5-flash-lite-live-preview",
])
async def test_agent_leg_receives_configured_model(tmp_path: Path, model_id: str) -> None:
    """The Live connect must be called with spec.agent_config.model, not a
    hardcoded constant (Task 9).  FakeLiveClient.connects records the model
    passed to each connect() call so we can assert it without a live session."""
    clock = VirtualClock()
    brain = FakeBrainClient([brain_response(end_call_reason="goal_resolved")])
    # Single-turn session: setup complete + end call
    turn1 = [
        FakeServerMessage(setup_complete=FakeSetupComplete(session_id="sess-m")),
        audio_msg(sine_pcm(200.0, SAMPLE_RATE_AGENT)),
        output_transcription_msg("Hello!", finished=True),
        generation_complete_msg(),
        turn_complete_msg(),
        usage_msg(),
    ]
    live_client = FakeLiveClient(sessions=[FakeLiveSession(turns=[turn1])])
    spec = make_spec(
        tmp_path,
        trial_id=f"trial-model-{model_id[:8]}",
        agent_config=AgentConfig(
            config_id="cfg-model-test",
            system_instruction="You are a helpful agent.",
            model=model_id,  # type: ignore[arg-type]
        ),
    )
    spec.artifacts_dir = tmp_path / spec.trial_id
    await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=live_client,
            genai_client=brain,
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    # The first (and only) connect() must carry the configured model id.
    assert live_client.connects, "expected at least one Live connect() call"
    assert live_client.connects[0]["model"] == model_id, (
        f"expected model {model_id!r}, got {live_client.connects[0]['model']!r}"
    )
