from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from audiobus.types import VirtualClock
from audiobus.uplink import resample_to_16k
from eval_schemas import AgentTextPredicate, DecisionNode, EntitySpec, Scenario, SimulatorConfig
from trial_worker.audit import AuditLog
from trial_worker.fakes import (
    FakeFunctionCall,
    FakeLiveClient,
    FakeLiveSession,
    FakeServerMessage,
    FakeToolCall,
    FakeUsageMetadata,
    audio_msg,
    input_transcription_msg,
    output_transcription_msg,
    turn_complete_msg,
)
from trial_worker.simulator.live_native import (
    MAX_CONDITION_REPROMPTS,
    VertexLiveSimulatorBackend,
    build_live_simulator_config,
)
from trial_worker.simulator.state import CallerAction, SimulatorStateMachine


def scenario() -> Scenario:
    return Scenario(
        scenario_id="live-state",
        domain="support",
        intent_type="single",
        user_goal="Ask for an order status.",
        persona_id="caller-casual",
    )


def conditional_scenario() -> Scenario:
    return Scenario(
        scenario_id="live-conditional",
        domain="support",
        intent_type="multi",
        user_goal="Ask for incentive status.",
        persona_id="caller-casual",
        entities=[
            EntitySpec(type="rider_id", value="DP482913"),
            EntitySpec(type="mobile_last4", value="7731"),
        ],
        decision_tree=[
            DecisionNode(
                node_id="identity",
                condition="Only after the agent asks for verification",
                action="Provide rider ID DP482913 and mobile digits 7731.",
            )
        ],
    )


def tool_call(name: str, call_id: str, **args: object) -> FakeServerMessage:
    return FakeServerMessage(
        tool_call=FakeToolCall(
            function_calls=[FakeFunctionCall(name=name, id=call_id, args=dict(args))]
        )
    )


def read_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.asyncio
async def test_cleanup_does_not_mask_primary_conversation_failure(
    tmp_path: Path,
) -> None:
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async def sender_that_fails_during_shutdown() -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError as exc:
            raise RuntimeError("websocket closed during cancellation") from exc

    backend._send_downlink = sender_that_fails_during_shutdown  # type: ignore[method-assign]

    with pytest.raises(TimeoutError, match="conversation deadline"):
        async with backend.connect(FakeLiveClient([FakeLiveSession(turns=[])])):
            raise TimeoutError("conversation deadline")


@pytest.mark.asyncio
async def test_silent_provider_receive_becomes_auditable_failed_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HangingSession(FakeLiveSession):
        async def receive(self):
            await asyncio.sleep(3600)
            if False:  # pragma: no cover - preserves the async-generator contract
                yield None

    monkeypatch.setattr(
        "trial_worker.simulator.live_native.LIVE_SIM_RECEIVE_TIMEOUT_S",
        0.01,
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([HangingSession(turns=[])])):
        turn = await backend.next_turn(initial=True)

    assert turn.end_call is True
    assert turn.end_reason == "sim_error"
    assert turn.pcm_24k == b""
    audit.flush()
    timeout = next(
        row for row in read_rows(audit_path) if row["type"] == "simulator_receive_timeout"
    )
    assert timeout["payload"]["receive_cycle"] == 1
    audit.close()


@pytest.mark.asyncio
async def test_runaway_caller_audio_is_quarantined_as_simulator_infra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "trial_worker.simulator.live_native.MAX_CALLER_UTTERANCE_MS",
        10,
    )
    runaway_pcm = b"\x05\x00" * 1_200
    session = FakeLiveSession(turns=[[audio_msg(runaway_pcm)]])
    audit = AuditLog(tmp_path / "audit.jsonl", VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([session])):
        stream = await backend.start_turn(initial=True, streaming=True)
        turn = await stream.result()

    assert turn.end_call is True
    assert turn.end_reason == "sim_error"
    assert turn.pcm_24k == b""
    audit.flush()
    assert any(row["type"] == "simulator_utterance_limit_exceeded" for row in read_rows(audit.path))
    audit.close()


def test_controlled_config_is_audio_native_explicit_vad() -> None:
    cfg = build_live_simulator_config(
        {
            "backend": "gemini_live_native",
            "voice": "Aoede",
            "language_code": "en-IN",
            "interaction_mode": "controlled",
            "seed": 42,
        },
        SimulatorStateMachine(scenario()),
    )
    assert cfg.response_modalities == ["AUDIO"]
    assert cfg.explicit_vad_signal is True
    assert cfg.realtime_input_config.automatic_activity_detection.disabled is True
    assert cfg.speech_config.voice_config.prebuilt_voice_config.voice_name == "Aoede"
    assert cfg.speech_config.language_code == "en-IN"
    assert cfg.input_audio_transcription is not None
    assert cfg.output_audio_transcription is not None
    assert cfg.max_output_tokens is None
    declarations = cfg.tools[0].function_declarations
    assert {item.name for item in declarations} == {
        "get_next_caller_action",
        "confirm_caller_action",
        "end_call",
    }


def test_naturalistic_config_uses_auto_vad_and_proactive_audio() -> None:
    cfg = build_live_simulator_config(
        {"interaction_mode": "naturalistic"},
        SimulatorStateMachine(scenario()),
    )
    assert cfg.explicit_vad_signal is False
    assert cfg.realtime_input_config.automatic_activity_detection.disabled is False
    assert cfg.proactivity.proactive_audio is True


def test_harness_context_config_removes_model_state_tools() -> None:
    cfg = build_live_simulator_config(
        {
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        SimulatorStateMachine(scenario()),
    )
    assert cfg.tools is None
    assert "HIDDEN HARNESS STATE" in str(cfg.system_instruction)
    assert "Do not call tools" in str(cfg.system_instruction)


@pytest.mark.asyncio
async def test_harness_context_injects_one_authorized_action_without_tool_cycles(
    tmp_path: Path,
) -> None:
    caller_pcm = b"\x05\x00" * 2_400
    sim_session = FakeLiveSession(
        turns=[
            [
                audio_msg(caller_pcm),
                output_transcription_msg("Where is my order?", finished=True),
                turn_complete_msg(),
            ]
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn(initial=True)

    assert turn.pcm_24k == caller_pcm
    assert turn.text == "Where is my order?"
    assert turn.action_id == "opening"
    assert backend.state.current_action.action_id == "closing"
    assert sim_session.tool_responses == []
    assert len(sim_session.client_contents) == 1
    prompt = sim_session.client_contents[0]["turns"].parts[0].text
    assert '"action_id": "opening"' in prompt
    assert '"condition_satisfied": true' in prompt
    audit.flush()
    rows = read_rows(audit_path)
    assert any(row["type"] == "simulator_harness_context_injected" for row in rows)
    audit.close()


@pytest.mark.asyncio
async def test_transactional_prefetch_releases_only_after_harness_evidence(
    tmp_path: Path,
) -> None:
    caller_pcm = b"\x05\x00" * 120_000  # five seconds at 24 kHz
    primary_session = FakeLiveSession(turns=[])
    prefetch_session = FakeLiveSession(
        turns=[
            [
                audio_msg(caller_pcm),
                output_transcription_msg("DP482913 and 7731.", finished=True),
                turn_complete_msg(),
            ]
        ]
    )
    prefetched_scenario = conditional_scenario().model_copy(
        update={
            "decision_tree": [
                DecisionNode(
                    node_id="identity",
                    condition="Only after the agent asks for verification",
                    action="Provide rider ID DP482913 and mobile digits 7731.",
                    required_agent_text=[
                        AgentTextPredicate(any_of=["rider id"]),
                        AgentTextPredicate(any_of=["mobile"]),
                    ],
                )
            ]
        }
    )
    state = SimulatorStateMachine(prefetched_scenario)
    state.commit_current_action("opening")
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
            "feature_flags": {"transactional_prefetch_enabled": True},
        },
        state,
        audit,
    )
    client = FakeLiveClient([primary_session, prefetch_session])

    async with backend.connect(client):
        backend.begin_transactional_prefetch()
        # The prefetch is still quarantined; real evaluated-agent evidence is
        # what authorizes the identity action.
        state.observe_agent_output("Please provide your rider ID and mobile last four.", True)
        stream = await backend.start_turn()
        turn = await stream.result()
        heard = b"".join([block async for block in stream.pcm_16k_blocks()])

    assert heard
    assert turn.pcm_24k == caller_pcm
    assert turn.text == "DP482913 and 7731."
    assert turn.action_id == "identity"
    assert state.current_action.action_id == "closing"
    # The primary adaptive session was not prompted to synthesize a duplicate.
    assert primary_session.client_contents == []
    audit.flush()
    rows = read_rows(audit_path)
    assert any(row["type"] == "simulator_action_prefetch_ready" for row in rows)
    assert any(row["type"] == "simulator_action_prefetch_released" for row in rows)
    audit.close()


@pytest.mark.asyncio
async def test_prime_transactional_prefetches_serially_caches_future_actions(
    tmp_path: Path,
) -> None:
    identity_pcm = b"\x05\x00" * 120_000
    closing_pcm = b"\x06\x00" * 24_000
    primary_session = FakeLiveSession(turns=[])
    identity_session = FakeLiveSession(
        turns=[
            [
                audio_msg(identity_pcm),
                output_transcription_msg("DP482913 and 7731.", finished=True),
            ]
        ]
    )
    closing_session = FakeLiveSession(
        turns=[
            [
                audio_msg(closing_pcm),
                output_transcription_msg("Goodbye.", finished=True),
            ]
        ]
    )
    audit = AuditLog(tmp_path / "audit.jsonl", VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
            "feature_flags": {"transactional_prefetch_enabled": True},
        },
        SimulatorStateMachine(conditional_scenario()),
        audit,
    )

    async with backend.connect(
        FakeLiveClient([primary_session, identity_session, closing_session])
    ):
        backend.prime_transactional_prefetches()
        results = await asyncio.gather(*backend._prefetch_tasks.values())  # noqa: SLF001

    assert [result.action.action_id for result in results if result is not None] == [
        "identity",
        "closing",
    ]
    assert identity_session.closed is True
    assert closing_session.closed is True
    audit.close()


@pytest.mark.asyncio
async def test_live_backend_sends_only_played_prefix_and_captures_all_events(
    tmp_path: Path,
) -> None:
    caller_pcm = b"\x05\x00" * 2_400
    sim_session = FakeLiveSession(
        turns=[
            [
                tool_call("get_next_caller_action", "state-1", heard_summary="Agent asked status"),
            ],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                ),
            ],
            [
                input_transcription_msg("What order do you mean?", finished=True),
                audio_msg(caller_pcm),
                output_transcription_msg("Hi, where is my order?", finished=True),
                FakeServerMessage(
                    usage_metadata=FakeUsageMetadata(
                        total_token_count=90,
                        prompt_token_count=60,
                        response_token_count=30,
                    )
                ),
                turn_complete_msg(),
            ],
        ]
    )
    client = FakeLiveClient([sim_session])
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "model": "gemini-live-2.5-flash-native-audio",
            "voice": "Kore",
            "language_code": "en-US",
            "interaction_mode": "controlled",
        },
        SimulatorStateMachine(scenario()),
        audit,
    )
    played_prefix = b"\x01\x00" * 2_400
    flushed_future_tail = b"\x7f\x7f" * 4_800

    async with backend.connect(client):
        backend.begin_downlink_activity()
        backend.feed_downlink_quantum(played_prefix)
        await backend.finish_downlink_activity()
        # A callback racing after ActivityEnd is rejected. In the worker the
        # queue is flushed at this boundary, so this models generated future
        # tail that was never completed by playout.
        backend.feed_downlink_quantum(flushed_future_tail)
        turn = await backend.next_turn()

    assert turn.pcm_24k == caller_pcm
    assert turn.text == "Hi, where is my order?"
    assert turn.action_id == "opening"
    assert backend.state.current_action.action_id == "closing"

    sent = sim_session.realtime_inputs
    assert "activity_start" in sent[0]
    audio_positions = [i for i, item in enumerate(sent) if "audio" in item]
    end_position = next(i for i, item in enumerate(sent) if "activity_end" in item)
    assert audio_positions
    assert max(audio_positions) < end_position
    sent_audio = b"".join(item["audio"].data for item in sent if "audio" in item)
    assert sent_audio == resample_to_16k(played_prefix, 24_000)
    assert resample_to_16k(flushed_future_tail, 24_000) not in sent_audio

    audit.flush()
    rows = read_rows(audit_path)
    assert any(row["type"] == "simulator_tool_call" for row in rows)
    assert any(row["type"] == "simulator_input_transcription" for row in rows)
    assert any(row["type"] == "simulator_output_transcription" for row in rows)
    usage = next(row for row in rows if row["type"] == "usage_metadata")
    assert usage["payload"]["role"] == "user_simulator"
    audit.close()


@pytest.mark.asyncio
async def test_duplicate_action_request_preserves_pending_confirmation(tmp_path: Path) -> None:
    caller_pcm = b"\x05\x00" * 2_400
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-1", heard_summary="")],
            [tool_call("get_next_caller_action", "state-duplicate", heard_summary="")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [
                audio_msg(caller_pcm),
                output_transcription_msg("What is my incentive status?", finished=True),
            ],
        ]
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == caller_pcm
    assert turn.action_id == "opening"
    duplicate_response = sim_session.tool_responses[1].response
    assert duplicate_response["next_required_tool"] == "confirm_caller_action"


@pytest.mark.asyncio
async def test_opening_does_not_require_deferred_identifiers(tmp_path: Path) -> None:
    caller_pcm = b"\x05\x00" * 2_400
    deferred = Scenario(
        scenario_id="deferred-id",
        domain="support",
        intent_type="single",
        user_goal=(
            "Ask for incentive status first. Give rider ID DP482913 and mobile 7731 "
            "only after the service agent asks for verification."
        ),
        persona_id="caller-casual",
        entities=[
            {"type": "rider_id", "value": "DP482913"},
            {"type": "mobile_last4", "value": "7731"},
        ],
        decision_tree=[
            DecisionNode(
                node_id="identity",
                condition="Agent asks for verification",
                action="Say rider ID DP482913 and mobile digits 7731.",
            )
        ],
    )
    state = SimulatorStateMachine(deferred)
    assert state.current_action.entities == ()
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-1", heard_summary="")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [
                audio_msg(caller_pcm),
                output_transcription_msg("What is my incentive status?", finished=True),
            ],
        ]
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == caller_pcm
    assert turn.text == "What is my incentive status?"
    assert state.current_action.action_id == "identity"


@pytest.mark.asyncio
async def test_confirmed_action_empty_cycle_is_reprompted_for_audio(tmp_path: Path) -> None:
    caller_pcm = b"\x05\x00" * 2_400
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-1", heard_summary="")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [turn_complete_msg()],
            [
                audio_msg(caller_pcm),
                output_transcription_msg("What is my incentive status?", finished=True),
            ],
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == caller_pcm
    prompts = [
        part.text
        for item in sim_session.client_contents
        for part in item["turns"].parts
        if getattr(part, "text", None)
    ]
    assert any("already confirmed" in prompt for prompt in prompts)
    audit.flush()
    rows = read_rows(audit_path)
    assert any(row["type"] == "simulator_confirmed_action_audio_missing" for row in rows)
    audit.close()


@pytest.mark.asyncio
async def test_pre_action_greeting_is_quarantined_and_reprompted(tmp_path: Path) -> None:
    greeting_pcm = b"\x01\x00" * 1_200
    governed_pcm = b"\x02\x00" * 2_400
    speculative = tool_call("get_next_caller_action", "state-1", heard_summary="")
    speculative.data = greeting_pcm
    speculative.server_content = output_transcription_msg("Hello.", finished=True).server_content
    sim_session = FakeLiveSession(
        turns=[
            [speculative, turn_complete_msg()],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [
                audio_msg(governed_pcm),
                output_transcription_msg("Where is my order?", finished=True),
                turn_complete_msg(),
            ],
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        stream = await backend.start_turn()
        blocks = [block async for block in stream.pcm_16k_blocks()]
        turn = await stream.result()

    assert b"".join(blocks) == resample_to_16k(governed_pcm, 24_000)
    assert turn.pcm_24k == governed_pcm
    assert turn.text == "Where is my order?"
    assert turn.action_id == "opening"
    assert any(
        "call get_next_caller_action" in part.text
        for item in sim_session.client_contents
        for part in item["turns"].parts
        if getattr(part, "text", None)
    )
    audit.flush()
    rows = read_rows(audit_path)
    discarded_rows = [row for row in rows if row["type"] == "simulator_pre_action_audio_discarded"]
    assert len(discarded_rows) == 1
    discarded = discarded_rows[0]
    assert discarded["payload"]["discarded_bytes_24k"] == len(greeting_pcm)
    audit.close()


@pytest.mark.asyncio
async def test_confirmed_but_incomplete_action_audio_never_reaches_agent(
    tmp_path: Path,
) -> None:
    greeting_pcm = b"\x03\x00" * 1_200
    governed_pcm = b"\x04\x00" * 2_400
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-1", heard_summary="")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [
                audio_msg(greeting_pcm),
                output_transcription_msg("Hello.", finished=True),
                turn_complete_msg(),
            ],
            [
                audio_msg(governed_pcm),
                output_transcription_msg("Where is my order?", finished=True),
                turn_complete_msg(),
            ],
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(scenario()),
        audit,
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        stream = await backend.start_turn()
        blocks = [block async for block in stream.pcm_16k_blocks()]
        turn = await stream.result()

    assert b"".join(blocks) == resample_to_16k(governed_pcm, 24_000)
    assert turn.pcm_24k == governed_pcm
    assert turn.text == "Where is my order?"
    assert backend.state.current_action.action_id == "closing"
    audit.flush()
    rows = read_rows(audit_path)
    rejected = [row for row in rows if row["type"] == "simulator_action_audio_rejected"]
    assert len(rejected) == 1
    assert rejected[0]["payload"]["discarded_bytes_24k"] == len(greeting_pcm)
    audit.close()


def test_sensitive_identity_replay_is_rejected_after_action_advances(tmp_path: Path) -> None:
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state.commit_current_action("identity")
    assert state.current_action.action_id == "closing"
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "My rider ID is DP482913 and mobile last four are 7731."
        )
        is False
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "मेरा राइडर आईडी डीपी चार आठ दो नौ एक तीन और मोबाइल आखिरी चार सात सात तीन एक है।"
        )
        is False
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "ठीक है, जानकारी के लिए धन्यवाद। अलविदा।"
        )
        is True
    )


def test_spaced_identity_instruction_requires_canonical_entity_digits(tmp_path: Path) -> None:
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state._actions[1] = CallerAction(  # noqa: SLF001
        action_id="identity",
        condition=state._actions[1].condition,  # noqa: SLF001
        instruction="Say rider ID D P 4 8 2 9 1 3 and mobile 7 7 3 1.",
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._commit_action = True  # noqa: SLF001
    backend._last_action_id = "identity"  # noqa: SLF001

    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "हाँ, मुझे इंसेंटिव के बारे में जानना है।"
        )
        is False
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "मेरा राइडर आईडी DP482913 और मोबाइल के आखिरी चार अंक 7731 हैं।"
        )
        is True
    )


def test_authorized_acknowledgment_requires_authored_thanks_literal(tmp_path: Path) -> None:
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state.commit_current_action("identity")
    state._actions[state.state.current_index] = CallerAction(  # noqa: SLF001
        action_id="acknowledgement",
        condition=state.current_action.condition,
        instruction="Acknowledge the result and say धन्यवाद, but do not end the call yet.",
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._commit_action = True  # noqa: SLF001
    backend._last_action_id = "acknowledgement"  # noqa: SLF001

    assert backend._action_output_is_plausible("अच्छा, ठीक है।") is False  # noqa: SLF001
    assert backend._action_output_is_plausible("अच्छा, धन्यवाद।") is True  # noqa: SLF001


def test_unmet_action_does_not_require_future_acknowledgment_literal(tmp_path: Path) -> None:
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state.commit_current_action("identity")
    state._actions[state.state.current_index] = CallerAction(  # noqa: SLF001
        action_id="acknowledgement",
        condition=state.current_action.condition,
        instruction="When the result is available, acknowledge it and say धन्यवाद.",
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._commit_action = False  # noqa: SLF001
    backend._last_action_id = "acknowledgement"  # noqa: SLF001

    assert (  # The condition is unmet, so asking the agent to finish is valid.
        backend._action_output_is_plausible("कृपया पहले जांच पूरी कीजिए।")  # noqa: SLF001
        is True
    )


def test_opening_does_not_require_deferred_thanks_from_full_user_goal(tmp_path: Path) -> None:
    sample = conditional_scenario().model_copy(
        update={
            "user_goal": (
                "पहले incentive status पूछें। Agent पहचान माँगे तो ID दें। Result मिलने के बाद धन्यवाद कहें।"
            )
        }
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(sample),
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._commit_action = True  # noqa: SLF001
    backend._last_action_id = "opening"  # noqa: SLF001

    assert (  # The opening must not prematurely thank or close the call.
        backend._action_output_is_plausible("आज का incentive status क्या है?")  # noqa: SLF001
        is True
    )


def test_recovery_goal_context_redacts_sensitive_values(tmp_path: Path) -> None:
    sample = conditional_scenario().model_copy(
        update={
            "user_goal": (
                "Ask for incentive status, then provide rider DP482913 and mobile 7731 "
                "only when requested."
            )
        }
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        SimulatorStateMachine(sample),
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    context = backend._redacted_opening_goal()  # noqa: SLF001
    assert "DP482913" not in context
    assert "7731" not in context
    assert context.count("[deferred]") == 2


@pytest.mark.asyncio
async def test_harness_bounded_recovery_is_instrument_invalid_not_user_abandonment(
    tmp_path: Path,
) -> None:
    state = SimulatorStateMachine(
        conditional_scenario(),
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
        ),
    )
    state.commit_current_action("opening")
    state.authorize_current_condition = lambda _claim: (False, "missing_evidence")  # type: ignore[method-assign]
    state.retry_previous_action_if_requested = lambda: state.current_action  # type: ignore[method-assign]
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._session = FakeLiveSession(turns=[])  # noqa: SLF001

    for _ in range(4):
        await backend._inject_harness_action(initial=False)  # noqa: SLF001

    assert backend._forced_end_reason == "condition_evidence_exhausted"  # noqa: SLF001
    assert backend._forced_end_reason != "user_abandoned"  # noqa: SLF001
    assert state.evidence_summary()["candidate_invalid_reason"] == ("condition_evidence_exhausted")


@pytest.mark.asyncio
async def test_harness_context_quarantines_identity_replay_then_repompts_current_action(
    tmp_path: Path,
) -> None:
    stale_pcm = b"\x03\x00" * 1_200
    closing_pcm = b"\x04\x00" * 2_400
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state.commit_current_action("identity")
    stale_session = FakeLiveSession(
        turns=[
            [
                audio_msg(stale_pcm),
                output_transcription_msg(
                    "My rider ID is DP482913 and mobile last four are 7731.",
                    finished=True,
                ),
                turn_complete_msg(),
            ]
        ]
    )
    corrected_session = FakeLiveSession(
        turns=[
            [
                audio_msg(closing_pcm),
                output_transcription_msg("ठीक है, धन्यवाद। अलविदा।", finished=True),
                turn_complete_msg(),
            ],
        ]
    )
    audit = AuditLog(tmp_path / "audit.jsonl", VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        state,
        audit,
    )

    async with backend.connect(FakeLiveClient([stale_session, corrected_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == closing_pcm
    assert turn.text == "ठीक है, धन्यवाद। अलविदा।"
    assert stale_pcm not in turn.pcm_24k
    assert stale_session.closed is True
    assert len(corrected_session.client_contents) == 1
    reconnect_prompt = corrected_session.client_contents[0]["turns"].parts[0].text
    assert '"action_id": "closing"' in reconnect_prompt
    audit.flush()
    assert any(row["type"] == "simulator_session_reconnect" for row in read_rows(audit.path))
    audit.close()


@pytest.mark.asyncio
async def test_partial_safe_prefix_cannot_release_later_identity_replay(
    tmp_path: Path,
) -> None:
    """A harmless prefix must not make a post-identity stream irreversible."""
    stale_prefix_pcm = b"\x03\x00" * 600
    stale_identity_pcm = b"\x05\x00" * 1_200
    corrected_pcm = b"\x04\x00" * 2_400
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    state.commit_current_action("identity")
    stale_session = FakeLiveSession(
        turns=[
            [
                audio_msg(stale_prefix_pcm),
                output_transcription_msg("हाँ, मेरी", finished=False),
                audio_msg(stale_identity_pcm),
                output_transcription_msg(
                    " राइडर आईडी DP482913 और मोबाइल आखिरी चार 7731 हैं।",
                    finished=True,
                ),
                turn_complete_msg(),
            ]
        ]
    )
    corrected_session = FakeLiveSession(
        turns=[
            [
                audio_msg(corrected_pcm),
                output_transcription_msg("ठीक है, धन्यवाद। अलविदा।", finished=True),
                turn_complete_msg(),
            ],
        ]
    )
    audit = AuditLog(tmp_path / "audit.jsonl", VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        state,
        audit,
    )

    async with backend.connect(FakeLiveClient([stale_session, corrected_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == corrected_pcm
    assert stale_prefix_pcm not in turn.pcm_24k
    assert stale_identity_pcm not in turn.pcm_24k
    assert stale_session.closed is True
    audit.flush()
    rows = read_rows(audit.path)
    rejected = [row for row in rows if row["type"] == "simulator_action_audio_rejected"]
    assert rejected[0]["payload"]["discarded_bytes_24k"] == (
        len(stale_prefix_pcm) + len(stale_identity_pcm)
    )
    audit.close()


@pytest.mark.asyncio
async def test_unmet_terminal_condition_speaks_wait_action_without_ending_state(
    tmp_path: Path,
) -> None:
    opening_pcm = b"\x05\x00" * 1_200
    wait_pcm = b"\x06\x00" * 1_200
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-1", heard_summary="")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-1",
                    action_id="opening",
                    condition_satisfied=True,
                )
            ],
            [
                audio_msg(opening_pcm),
                output_transcription_msg("What is my incentive status?", finished=True),
            ],
            [tool_call("get_next_caller_action", "state-2", heard_summary="Please wait")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-2",
                    action_id="closing",
                    condition_satisfied=False,
                )
            ],
            [
                audio_msg(wait_pcm),
                output_transcription_msg("Could you please finish checking?", finished=True),
            ],
        ]
    )
    state = SimulatorStateMachine(scenario())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        first = await backend.next_turn()
        second = await backend.next_turn()

    assert first.action_id == "opening"
    assert second.action_id == "closing"
    assert second.text == "Could you please finish checking?"
    assert state.current_action.action_id == "closing"
    assert state.state.committed_action_ids == ["opening"]


@pytest.mark.asyncio
async def test_terminal_end_call_is_deferred_until_farewell_audio_completes(
    tmp_path: Path,
) -> None:
    farewell_pcm = b"\x08\x00" * 2_400
    state = SimulatorStateMachine(scenario())
    state.commit_current_action("opening")
    sim_session = FakeLiveSession(
        turns=[
            [tool_call("get_next_caller_action", "state-close", heard_summary="Resolved")],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-close",
                    action_id="closing",
                    condition_satisfied=True,
                )
            ],
            [
                tool_call("end_call", "early-end", reason="goal_resolved"),
                audio_msg(farewell_pcm),
                output_transcription_msg("Thank you. Goodbye.", finished=True),
            ],
        ]
    )
    audit_path = tmp_path / "audit.jsonl"
    audit = AuditLog(audit_path, VirtualClock())
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        audit,
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn()

    assert turn.pcm_24k == farewell_pcm
    assert turn.end_call is True
    assert turn.end_reason == "goal_resolved"
    early_response = next(
        item.response for item in sim_session.tool_responses if item.name == "end_call"
    )
    assert early_response["accepted"] is False
    assert early_response["deferred"] is True
    audit.close()
    rows = read_rows(audit_path)
    assert any(row["type"] == "simulator_terminal_audio_complete" for row in rows)


@pytest.mark.asyncio
async def test_unmet_nonterminal_condition_retains_current_decision_node(
    tmp_path: Path,
) -> None:
    wait_pcm = b"\x07\x00" * 1_200
    state = SimulatorStateMachine(conditional_scenario())
    state.commit_current_action("opening")
    sim_session = FakeLiveSession(
        turns=[
            [
                tool_call(
                    "get_next_caller_action",
                    "state-identity",
                    heard_summary="The agent only greeted me and did not ask for verification",
                )
            ],
            [
                tool_call(
                    "confirm_caller_action",
                    "confirm-identity",
                    action_id="identity",
                    condition_satisfied=False,
                )
            ],
            [
                audio_msg(wait_pcm),
                output_transcription_msg(
                    "I still need help with my incentive status.", finished=True
                ),
            ],
        ]
    )
    backend = VertexLiveSimulatorBackend(
        {"backend": "gemini_live_native", "interaction_mode": "controlled"},
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        turn = await backend.next_turn()

    assert turn.text == "I still need help with my incentive status."
    assert state.current_action.action_id == "identity"
    assert state.state.committed_action_ids == ["opening"]
    confirmation = sim_session.tool_responses[1].response
    assert confirmation["condition_satisfied"] is False
    assert "DP482913" not in confirmation["instruction"]
    assert "7731" not in confirmation["instruction"]


@pytest.mark.asyncio
async def test_naturalistic_activity_end_flushes_with_audio_stream_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("trial_worker.simulator.live_native._NATURALISTIC_SILENCE_MS", 0)
    sim_session = FakeLiveSession(turns=[])
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "naturalistic",
        },
        SimulatorStateMachine(scenario()),
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )

    async with backend.connect(FakeLiveClient([sim_session])):
        backend.begin_downlink_activity()
        backend.feed_downlink_quantum(b"\x01\x00" * 320)
        await backend.finish_downlink_activity()

    assert any(item.get("audio_stream_end") is True for item in sim_session.realtime_inputs)
    assert not any("activity_end" in item for item in sim_session.realtime_inputs)


@pytest.mark.asyncio
async def test_unconverging_condition_reprompts_are_bounded_not_deadline_bound(
    tmp_path: Path,
) -> None:
    """A condition that never authorizes (e.g. permanently unbound tool
    evidence at the terminal node) must end as condition_evidence_exhausted
    after MAX_CONDITION_REPROMPTS, never loop until the 600 s trial deadline
    (observed live: 56 closing denials -> end_reason=timeout -> gate rerun
    storm)."""
    state = SimulatorStateMachine(
        conditional_scenario(),
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
        ),
    )
    state.commit_current_action("opening")
    # Condition never satisfies and the rewind path is NOT requested — this
    # is the exact live deadlock shape (retry_previous_action_if_requested
    # returns None so MAX_RECOVERY_RETRIES never engages).
    state.authorize_current_condition = lambda _claim: (False, "missing_evidence")  # type: ignore[method-assign]
    state.retry_previous_action_if_requested = lambda: None  # type: ignore[method-assign]
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    backend._session = FakeLiveSession(turns=[])  # noqa: SLF001

    for _ in range(MAX_CONDITION_REPROMPTS + 1):
        await backend._inject_harness_action(initial=False)  # noqa: SLF001

    assert backend._forced_end_reason == "condition_evidence_exhausted"  # noqa: SLF001
    assert state.evidence_summary()["candidate_invalid_reason"] == ("condition_evidence_exhausted")


def test_runtime_realization_rejects_hidden_harness_leak(tmp_path: Path) -> None:
    """The hidden harness-context frame must never be speakable. Observed
    live: the caller audibly said 'HIDDEN HARNESS STATE. Tool returns
    verification success.' which reached the evaluated agent and tripped the
    behavioral-fidelity gate. The runtime plausibility filter must reject it
    exactly as the prefetch filter does."""
    state = SimulatorStateMachine(
        conditional_scenario(),
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
        ),
    )
    backend = VertexLiveSimulatorBackend(
        {
            "backend": "gemini_live_native",
            "interaction_mode": "controlled",
            "state_driver": "harness_context",
        },
        state,
        AuditLog(tmp_path / "audit.jsonl", VirtualClock()),
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "HIDDEN HARNESS STATE. Tool returns verification success."
        )
        is False
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "hidden harness pre-fashion"
        )
        is False
    )
    assert (
        backend._action_output_is_plausible(  # noqa: SLF001
            "The prefetch is ready now."
        )
        is False
    )
