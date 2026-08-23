"""Fully faked dual-Live worker integration.

Proves the native caller uses a separate session, consumes played downlink
prefixes, traverses the existing MicStream perturbation path and terminates a
normal multi-turn call without the text brain/TTS synthesizer.
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from audiobus.types import VirtualClock
from eval_mocks.airline import AIRLINE_IGNORE_FIELDS, airline_toolset, scenario_simple_rebook
from eval_schemas import AgentConfig, BargeInSpec, DegradationSpec, PerturbationSpec
from trial_worker import TrialSpec, TrialWorker
from trial_worker.fakes import (
    FakeFunctionCall,
    FakeLiveClient,
    FakeLiveSession,
    FakeServerMessage,
    FakeToolCall,
    FakeUsageMetadata,
    audio_msg,
    generation_complete_msg,
    output_transcription_msg,
    turn_complete_msg,
)


def sine_pcm(duration_ms: float, rate: int, freq: float) -> bytes:
    samples = int(rate * duration_ms / 1000)
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * freq * t) * 0.25 * 32767).astype("<i2").tobytes()


async def drive(coro: Any, clock: VirtualClock) -> Any:
    task = asyncio.create_task(coro)
    for _ in range(20_000):
        for _ in range(20):
            await asyncio.sleep(0)
        if task.done():
            return task.result()
        clock.advance(20.0)
    task.cancel()
    raise AssertionError("dual-Live worker did not finish")


def sim_tool(name: str, call_id: str, **args: object) -> FakeServerMessage:
    return FakeServerMessage(
        tool_call=FakeToolCall(
            function_calls=[FakeFunctionCall(name=name, id=call_id, args=dict(args))]
        )
    )


def usage(tokens: int) -> FakeServerMessage:
    return FakeServerMessage(
        usage_metadata=FakeUsageMetadata(
            total_token_count=tokens,
            prompt_token_count=tokens - 10,
            response_token_count=10,
        )
    )


def wav_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as handle:
        return handle.readframes(handle.getnframes())


@pytest.mark.asyncio
async def test_dual_live_worker_is_causal_perturbed_and_multi_turn(tmp_path: Path) -> None:
    initial_caller = sine_pcm(360.0, 24_000, 430.0)
    second_caller = sine_pcm(320.0, 24_000, 510.0)
    agent_audio = sine_pcm(4_000.0, 24_000, 280.0)

    sim_session = FakeLiveSession(
        turns=[
            [
                sim_tool("get_next_caller_action", "sim-state-1", heard_summary="call opened"),
            ],
            [
                sim_tool(
                    "confirm_caller_action",
                    "sim-confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                ),
            ],
            [
                audio_msg(initial_caller),
                output_transcription_msg(
                    "Hi, move booking QF7HK2 from FL100 to FL200.", finished=True
                ),
                usage(70),
                turn_complete_msg(),
            ],
            [
                sim_tool(
                    "get_next_caller_action",
                    "sim-state-2",
                    heard_summary="Agent asked for the booking details",
                ),
            ],
            [
                sim_tool(
                    "confirm_caller_action",
                    "sim-confirm-2",
                    action_id="closing",
                    condition_satisfied=True,
                ),
            ],
            [
                sim_tool("end_call", "sim-end", reason="goal_resolved"),
                audio_msg(second_caller),
                output_transcription_msg("Thank you, goodbye.", finished=True),
                usage(90),
                turn_complete_msg(),
            ],
        ]
    )
    simulator_client = FakeLiveClient([sim_session])
    agent_session = FakeLiveSession(
        turns=[
            [
                audio_msg(agent_audio),
                output_transcription_msg("Please tell me your booking details.", finished=True),
                generation_complete_msg(),
                turn_complete_msg(),
                usage(100),
            ]
        ]
    )
    agent_client = FakeLiveClient([agent_session])
    clock = VirtualClock()
    scenario = scenario_simple_rebook().model_copy(update={"expected_tool_calls": []}, deep=True)
    spec = TrialSpec(
        trial_id="dual-live",
        scenario=scenario,
        agent_config=AgentConfig(
            config_id="fixed-agent",
            system_instruction="You are the service agent.",
        ),
        artifacts_dir=tmp_path / "dual-live",
        seed=19,
        max_duration_ms=60_000,
        simulator_config={
            "backend": "gemini_live_native",
            "model": "gemini-live-2.5-flash-native-audio",
            "voice": "Aoede",
            "language_code": "en-US",
            "interaction_mode": "controlled",
            "simulator_release": "vertex-live-native-v1-test",
            "condition_evidence_mode": "model_claim_experimental",
            "evidence_contract_version": "model-claim-v1",
        },
        simulator_config_hash="sha256:test-native",
        condition_evidence_series_key="a" * 64,
        # Force a causal prefix interruption and a nonlinear codec transform.
        perturbation=PerturbationSpec(
            id="native-barge-codec",
            degradation=DegradationSpec(mulaw_8k=True),
            barge_in=BargeInSpec(prob=1.0, min_frac=0.25, max_frac=0.25),
        ),
        enable_backchannels=False,
    )

    result = await drive(
        TrialWorker().run(
            spec,
            live_client=agent_client,
            genai_client=simulator_client,
            simulator_live_client=simulator_client,
            toolset=airline_toolset(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )

    assert result.end_reason == "goal_resolved"
    assert len(agent_client.connects) == 1
    assert len(simulator_client.connects) == 1
    assert agent_client.connects[0]["model"] == "gemini-live-2.5-flash-native-audio"
    assert simulator_client.connects[0]["model"] == "gemini-live-2.5-flash-native-audio"
    assert result.usage["legs"]["agent_under_test"]["total_tokens"] == 100
    assert result.usage["legs"]["user_simulator"]["total_tokens"] == 160
    assert result.usage["simulator_config_hash"] == "sha256:test-native"
    # The first agent turn is interrupted after its finished transcription.
    # Worker-level TeeSink wiring must discard that pending evidence rather
    # than committing words that were not heard through uninterrupted playout.
    evidence = result.usage["condition_evidence"]
    assert evidence["instrument_series_key"] == "a" * 64
    assert evidence["mode"] == "model_claim_experimental"
    assert evidence["committed_agent_turns"] == 0
    assert evidence["pending_agent_turns"] == 0
    assert evidence["discarded_agent_turns"] == 1
    assert evidence["observed_tool_attempts"] == 0
    assert evidence["cancelled_tool_attempts"] == 0
    assert evidence["unbound_tool_attempts"] == 0
    assert evidence["tool_order_ok"] is True
    assert evidence["canonical_db_truth"] is False
    # Naturalistic flush races can emit trailing unpaired boundaries; those
    # stay visible as anomalies without reviving the discarded transcript.
    assert evidence["pairing_anomalies"] >= 1
    assert sum(item.get("audio_stream_end") is True for item in agent_session.realtime_inputs) == 2

    events = [
        json.loads(line)
        for line in (spec.artifacts_dir / "bus_events.jsonl").read_text().splitlines()
    ]
    assert sum(event["type"] == "user_speech" for event in events) == 2
    assert any(event["type"] == "simulator_barge_in_trigger" for event in events)
    interrupted = [event for event in events if event["type"] == "interrupted"]
    assert interrupted and interrupted[0]["unplayed_ms"] > 0
    user_start = next(
        event["timestamp_ms"]
        for event in events
        if event["type"] == "user_speech_start" and event.get("turn_index") == 2
    )
    trigger = next(
        event["timestamp_ms"] for event in events if event["type"] == "simulator_barge_in_trigger"
    )
    # The policy may arm on an agent prefix, but the actual interruption is
    # causal only after caller audio begins. The old native path flushed at
    # arm time, several synthesis seconds before this user_speech_start.
    assert user_start <= trigger <= interrupted[0]["timestamp_ms"]

    # Both native turns travelled through MicStream. user_dry is the resampled
    # native PCM; the µ-law stage makes the on-wire user channel observably
    # different while keeping equal timeline length.
    user_dry = wav_pcm(spec.artifacts_dir / "user_dry.wav")
    user_wire = wav_pcm(spec.artifacts_dir / "user.wav")
    assert len(user_dry) == len(user_wire)
    assert user_dry != user_wire

    # The simulator's sole audio input is shorter than the generated 4 s
    # agent turn because its downlink activity closes at the policy's causal
    # prefix. Agent playout itself continues until caller audio is on wire.
    sim_audio = b"".join(
        item["audio"].data for item in sim_session.realtime_inputs if "audio" in item
    )
    assert 0 < len(sim_audio) < 16_000 * 2 * 4.0
    assert (
        b"".join(item["audio"].data for item in sim_session.realtime_inputs if "audio" in item)
        == sim_audio
    )
