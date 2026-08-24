"""AgentLeg against fakes + VirtualClock + real PlayoutQueue + tmp AuditLog."""

import asyncio
import json

import pytest
from audiobus.playout import PlayoutQueue
from audiobus.types import ListSink, VirtualClock
from eval_schemas import AgentConfig
from google.genai import types
from trial_worker.audit import AuditLog
from trial_worker.config_builder import MODEL_ID, build_live_config
from trial_worker.fakes import (
    FakeFunctionCall,
    FakeGoAway,
    FakeLiveClient,
    FakeLiveSession,
    FakeServerMessage,
    FakeSessionResumptionUpdate,
    FakeSetupComplete,
    FakeToolCall,
    FakeToolCallCancellation,
    FakeUsageMetadata,
    audio_msg,
    generation_complete_msg,
    input_transcription_msg,
    interrupted_msg,
    make_api_error,
    output_transcription_msg,
    turn_complete_msg,
)
from trial_worker.session import AgentLeg, AgentLegError, LegCallbacks

PCM_100MS = b"\x01\x00" * 2400  # 100 ms at 24 kHz 16-bit mono


def setup_msg(session_id="sess-1"):
    return FakeServerMessage(setup_complete=FakeSetupComplete(session_id=session_id))


def handle_msg(handle):
    return FakeServerMessage(
        session_resumption_update=FakeSessionResumptionUpdate(new_handle=handle, resumable=True)
    )


def usage_msg(total=10):
    return FakeServerMessage(usage_metadata=FakeUsageMetadata(total_token_count=total))


def go_away_msg():
    return FakeServerMessage(go_away=FakeGoAway(time_left="60s"))


class Rig:
    """One AgentLeg wired to fakes, a VirtualClock and a real PlayoutQueue."""

    def __init__(self, tmp_path, client, callbacks=None):
        self.clock = VirtualClock()
        self.sink = ListSink()
        self.playout = PlayoutQueue(self.clock, self.sink, jitter_target_ms=0)
        self.audit_path = tmp_path / "audit_log.jsonl"
        self.audit = AuditLog(self.audit_path, self.clock)
        self.client = client
        self.leg = AgentLeg(
            model_id=MODEL_ID,
            live_config=build_live_config(AgentConfig(config_id="test", system_instruction="Hi.")),
            clock=self.clock,
            audit=self.audit,
            playout=self.playout,
            callbacks=callbacks,
        )

    def audit_rows(self):
        self.audit.flush()
        return [json.loads(line) for line in self.audit_path.read_text().splitlines()]

    async def settle(self, ms, step=20.0):
        """Advance virtual time, letting the playout task interleave."""
        elapsed = 0.0
        while elapsed < ms:
            for _ in range(10):
                await asyncio.sleep(0)
            self.clock.advance(step)
            elapsed += step
        for _ in range(10):
            await asyncio.sleep(0)


async def test_two_turn_conversation(tmp_path):
    input_fragments, output_fragments = [], []
    callbacks = LegCallbacks(
        on_input_transcription=lambda t, f: input_fragments.append((t, f)),
        on_output_transcription=lambda t, f: output_fragments.append((t, f)),
    )
    session = FakeLiveSession(
        turns=[
            [
                setup_msg(),
                handle_msg("h-1"),
                input_transcription_msg("hi there", finished=True),
                audio_msg(PCM_100MS),
                output_transcription_msg("Hello", finished=False),
                output_transcription_msg("! How can I help?", finished=True),
                generation_complete_msg(),
                usage_msg(11),
                turn_complete_msg(),
            ],
            [
                audio_msg(PCM_100MS),
                output_transcription_msg("Anything else?", finished=True),
                usage_msg(22),
                turn_complete_msg(),
            ],
        ]
    )
    rig = Rig(tmp_path, FakeLiveClient([session]), callbacks)
    rig.playout.start()
    try:
        async with rig.leg.connect(rig.client):
            assert await rig.leg.drain_turn()
            await rig.settle(300)  # turn 1 audio plays out fully
            assert await rig.leg.drain_turn()
            await rig.settle(300)
            rig.leg.stop()
    finally:
        await rig.playout.aclose()

    # playout got fed and marked complete per turn: start/end fired twice
    playout_events = [e["type"] for e in rig.sink.events]
    assert playout_events.count("agent_speech_start") == 2
    assert playout_events.count("agent_speech_end") == 2

    rows = rig.audit_rows()
    row_types = [r["type"] for r in rows]
    assert row_types == [
        "setup_complete",
        "session_resumption",
        "input_transcription",
        "output_transcription",
        "output_transcription",
        "usage_metadata",
        "output_transcription",
        "usage_metadata",
        # Both audio messages (one per turn) land in the same 500 ms bus-time
        # bucket (bus_ms stays < 500 ms during the test) and are flushed as one
        # aggregated downlink_recv event when the session context exits.
        "downlink_recv",
    ]
    # ordered per turn, and turn indices advance; downlink_recv carries the
    # turn of the first audio message that opened the bucket (turn 0).
    assert [r["turn"] for r in rows] == [0, 0, 0, 0, 0, 0, 1, 1, 0]
    assert rows[0]["session"]["session_id"] == "sess-1"
    assert rows[5]["usage"]["total_token_count"] == 11
    assert rows[7]["usage"]["total_token_count"] == 22

    assert rig.leg.session_id == "sess-1"
    assert rig.leg.latest_handle == "h-1"
    assert rig.leg.resumed is False
    assert input_fragments == [("hi there", True)]
    assert output_fragments == [
        ("Hello", False),
        ("! How can I help?", True),
        ("Anything else?", True),
    ]


async def test_tool_call_turn(tmp_path):
    calls = []

    async def on_tool_call(call):
        calls.append(call)
        return {"result": "sunny"}

    session = FakeLiveSession(
        turns=[
            [
                FakeServerMessage(
                    tool_call=FakeToolCall(
                        function_calls=[
                            FakeFunctionCall(name="get_weather", id="c1", args={"city": "Kyoto"})
                        ]
                    )
                ),
                turn_complete_msg(),
            ]
        ]
    )
    rig = Rig(tmp_path, FakeLiveClient([session]), LegCallbacks(on_tool_call=on_tool_call))
    async with rig.leg.connect(rig.client):
        await rig.leg.drain_turn()
        rig.leg.stop()

    assert [c.id for c in calls] == ["c1"]
    assert len(session.tool_responses) == 1
    fr = session.tool_responses[0]
    assert isinstance(fr, types.FunctionResponse)
    assert fr.id == "c1"  # id passed through (optional on Vertex, kept anyway)
    assert fr.name == "get_weather"
    assert fr.response == {"result": "sunny"}

    rows = rig.audit_rows()
    tool_rows = [r for r in rows if r["type"] in ("tool_call", "tool_response")]
    assert [r["type"] for r in tool_rows] == ["tool_call", "tool_response"]
    assert tool_rows[0]["tool_name"] == "get_weather"
    assert tool_rows[0]["tool_call_id"] == "c1"
    assert tool_rows[0]["arguments"] == {"city": "Kyoto"}
    assert tool_rows[1]["response"] == {"result": "sunny"}


async def test_end_audio_stream_flushes_cached_input_without_closing_session(tmp_path):
    session = FakeLiveSession(turns=[])
    rig = Rig(tmp_path, FakeLiveClient([session]))

    async with rig.leg.connect(rig.client):
        await rig.leg.send_audio(b"\x01\x00" * 320)
        await rig.leg.end_audio_stream()

    assert "audio" in session.realtime_inputs[0]
    assert session.realtime_inputs[1] == {"audio_stream_end": True}
    assert session.closed is True
    rows = rig.audit_rows()
    assert any(row["type"] == "input_audio_stream_end" for row in rows)


async def test_tool_call_cancellation(tmp_path):
    cancelled = []
    session = FakeLiveSession(
        turns=[
            [
                FakeServerMessage(
                    tool_call_cancellation=FakeToolCallCancellation(ids=["c1", "c2"])
                ),
                turn_complete_msg(),
            ]
        ]
    )
    rig = Rig(
        tmp_path,
        FakeLiveClient([session]),
        LegCallbacks(on_tool_call_cancellation=cancelled.extend),
    )
    async with rig.leg.connect(rig.client):
        await rig.leg.drain_turn()
        rig.leg.stop()

    assert cancelled == ["c1", "c2"]
    row = next(r for r in rig.audit_rows() if r["type"] == "tool_call_cancellation")
    assert row["payload"]["ids"] == ["c1", "c2"]


async def test_interrupted_mid_turn_flushes_playout(tmp_path):
    flushes = []
    session = FakeLiveSession(
        turns=[[audio_msg(PCM_100MS), interrupted_msg(), turn_complete_msg()]]
    )
    rig = Rig(tmp_path, FakeLiveClient([session]), LegCallbacks(on_interrupted=flushes.append))
    # playout task NOT started: nothing plays, so the whole 100 ms is unplayed
    async with rig.leg.connect(rig.client):
        await rig.leg.drain_turn()
        rig.leg.stop()

    row = next(r for r in rig.audit_rows() if r["type"] == "interrupted")
    assert row["played_ms"] == 0.0
    assert row["unplayed_ms"] == pytest.approx(100.0)
    assert flushes == [{"played_ms": 0.0, "unplayed_ms": pytest.approx(100.0)}]
    assert rig.playout.depth_ms == 0.0  # queue actually flushed
    # Bus event (not audit row) must carry server_yield provenance.
    bus_evt = next(e for e in rig.sink.events if e["type"] == "interrupted")
    assert bus_evt["cause"] == "server_yield"


async def test_go_away_then_api_error_reconnects_with_handle(tmp_path):
    s1 = FakeLiveSession(
        turns=[[setup_msg("sess-1"), handle_msg("h-42"), go_away_msg(), turn_complete_msg()]]
    )
    # after the proactive go_away reconnect, the next receive dies mid-stream
    s2 = FakeLiveSession(turns=[[handle_msg("h-43"), make_api_error("socket dropped")]])
    s3 = FakeLiveSession(turns=[[turn_complete_msg()]])
    client = FakeLiveClient([s1, s2, s3])
    rig = Rig(tmp_path, client)

    async with rig.leg.connect(client):
        assert await rig.leg.drain_turn()  # go_away → proactive reconnect
        assert rig.leg.resumed is True
        assert len(client.connects) == 2
        assert client.connects[1]["config"].session_resumption.handle == "h-42"
        assert client.connects[1]["config"].session_resumption.transparent is True

        assert await rig.leg.drain_turn()  # APIError mid-stream → reconnect
        assert len(client.connects) == 3
        assert client.connects[2]["config"].session_resumption.handle == "h-43"
        rig.leg.stop()

    # the base config was never mutated
    assert rig.leg._live_config.session_resumption.handle is None
    row_types = [r["type"] for r in rig.audit_rows()]
    assert row_types.count("disconnect") == 2
    assert row_types.count("reconnect") == 2
    reasons = [r["session"]["reason"] for r in rig.audit_rows() if r["type"] == "disconnect"]
    assert reasons[0] == "go_away"
    assert reasons[1].startswith("api_error")


async def test_reconnect_cap_raises_after_three_failures(tmp_path):
    s1 = FakeLiveSession(turns=[[handle_msg("h-9"), make_api_error("dropped")]])
    # initial connect succeeds; all 3 reconnect attempts fail
    client = FakeLiveClient(
        [s1, make_api_error("refused"), make_api_error("refused"), make_api_error("refused")]
    )
    rig = Rig(tmp_path, client)

    async with rig.leg.connect(client):
        with pytest.raises(AgentLegError, match="3 attempts"):
            await rig.leg.drain_turn()
        rig.leg.stop()

    rows = rig.audit_rows()
    assert [r["type"] for r in rows].count("reconnect_failed") == 3
    assert len(client.connects) == 4  # initial + 3 failed reconnect attempts
    assert rig.leg.resumed is False


async def test_send_audio_and_client_content(tmp_path):
    session = FakeLiveSession(turns=[])
    rig = Rig(tmp_path, FakeLiveClient([session]))
    async with rig.leg.connect(rig.client):
        await rig.leg.send_audio(b"\x00\x00" * 320)
        await rig.leg.send_text_client_content("prior context", turn_complete=False)
        rig.leg.stop()

    blob = session.realtime_inputs[0]["audio"]
    assert isinstance(blob, types.Blob)
    assert blob.mime_type == "audio/pcm;rate=16000"
    assert blob.data == b"\x00\x00" * 320
    cc = session.client_contents[0]
    assert cc["turn_complete"] is False
    assert cc["turns"].parts[0].text == "prior context"


async def test_audit_log_close_idempotent_and_counts(tmp_path):
    clock = VirtualClock()
    audit = AuditLog(tmp_path / "a.jsonl", clock)
    clock.advance(5)
    audit.emit("setup_complete", session={"session_id": "s"})
    clock.advance(5)
    audit.emit("usage_metadata", usage={"total": 1})
    assert audit.count == 2
    audit.close()
    audit.close()  # idempotent
    with pytest.raises(ValueError, match="closed"):
        audit.emit("go_away")
    rows = [json.loads(line) for line in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert [r["timestamp_ms"] for r in rows] == [5.0, 10.0]


# --------------- Task 6: socket-arrival audit events (uplink_sent / downlink_recv) ------


async def test_downlink_recv_audit_event(tmp_path):
    """Two audio messages from server → ≥1 downlink_recv audit event with bytes > 0."""
    session = FakeLiveSession(
        turns=[[audio_msg(PCM_100MS), audio_msg(PCM_100MS), turn_complete_msg()]]
    )
    rig = Rig(tmp_path, FakeLiveClient([session]))
    async with rig.leg.connect(rig.client):
        await rig.leg.drain_turn()
        rig.leg.stop()

    rows = rig.audit_rows()
    recv_rows = [r for r in rows if r["type"] == "downlink_recv"]
    assert recv_rows, "expected ≥1 downlink_recv event"
    assert recv_rows[0]["bytes"] > 0


async def test_uplink_sent_audit_event(tmp_path):
    """After a send_audio call → ≥1 uplink_sent audit event."""
    session = FakeLiveSession(turns=[])
    rig = Rig(tmp_path, FakeLiveClient([session]))
    async with rig.leg.connect(rig.client):
        await rig.leg.send_audio(PCM_100MS)
        rig.leg.stop()

    rows = rig.audit_rows()
    sent_rows = [r for r in rows if r["type"] == "uplink_sent"]
    assert sent_rows, "expected ≥1 uplink_sent event"


async def test_downlink_recv_bucketing(tmp_path):
    """Two audio messages in the same 500 ms bus window → ONE event, count=2, summed bytes.

    Also verifies that bus_ms is anchored to the bucket-open time (first message)
    and NOT to flush time, which can be later.
    """
    # VirtualClock starts at 0; both messages land at bus_ms=0 (bucket 0) and are
    # flushed together when the session context exits.
    session = FakeLiveSession(
        turns=[[audio_msg(PCM_100MS), audio_msg(PCM_100MS), turn_complete_msg()]]
    )
    rig = Rig(tmp_path, FakeLiveClient([session]))
    async with rig.leg.connect(rig.client):
        # Both audio messages arrive while VirtualClock is at 0 ms.
        await rig.leg.drain_turn()
        # Advance clock so that flush time (session exit) differs from bucket-open
        # time; the bucket still belongs to key=0 (< 500 ms) so no mid-stream flush.
        rig.clock.advance(200)
        rig.leg.stop()

    rows = rig.audit_rows()
    recv_rows = [r for r in rows if r["type"] == "downlink_recv"]
    assert len(recv_rows) == 1, f"expected 1 downlink_recv (bucketed), got {len(recv_rows)}"
    assert recv_rows[0]["count"] == 2
    assert recv_rows[0]["bytes"] == len(PCM_100MS) * 2
    # bus_ms must reflect when the bucket opened (first message at 0 ms),
    # not when the bucket was flushed on session exit (200 ms).
    assert recv_rows[0]["bus_ms"] == 0.0
