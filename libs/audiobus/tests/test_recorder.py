"""Tests for the trial recorder (spec §7.3 recording, §7.5 bus_events)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import numpy as np

from audiobus.recorder import ChannelRecorder, JsonlEventSink, TrialRecorder
from audiobus.types import SAMPLE_RATE_AGENT, SAMPLE_RATE_USER, EventSink, VirtualClock
from eval_schemas import BusEvent


def sine_pcm(freq_hz: float, duration_ms: int, sample_rate: int) -> bytes:
    """16-bit LE mono sine wave."""
    n = duration_ms * sample_rate // 1000
    samples = (int(20000 * math.sin(2 * math.pi * freq_hz * i / sample_rate)) for i in range(n))
    return struct.pack(f"<{n}h", *samples)


def read_wav(path: Path) -> tuple[wave._wave_params, bytes]:
    with wave.open(str(path), "rb") as wf:
        return wf.getparams(), wf.readframes(wf.getnframes())


class TestChannelRecorder:
    def test_wav_round_trip(self, tmp_path: Path) -> None:
        pcm = sine_pcm(440.0, 250, 16_000)
        rec = ChannelRecorder(tmp_path / "u.wav", 16_000)
        rec.write(pcm[: len(pcm) // 2])
        rec.write(pcm[len(pcm) // 2 :])
        rec.close()

        params, payload = read_wav(tmp_path / "u.wav")
        assert params.nchannels == 1
        assert params.sampwidth == 2
        assert params.framerate == 16_000
        assert payload == pcm

    def test_write_silence_exact_frames(self, tmp_path: Path) -> None:
        # Rounding rule: nearest whole frame. 100 ms is exact at both rates.
        for rate, expected_frames in ((16_000, 1600), (24_000, 2400)):
            rec = ChannelRecorder(tmp_path / f"s{rate}.wav", rate)
            rec.write_silence(100)
            rec.close()
            params, payload = read_wav(tmp_path / f"s{rate}.wav")
            assert params.nframes == expected_frames
            assert payload == b"\x00" * (expected_frames * 2)

    def test_write_silence_rounds_to_nearest_frame(self, tmp_path: Path) -> None:
        rec = ChannelRecorder(tmp_path / "r.wav", 16_000)
        rec.write_silence(0.1)  # 1.6 frames -> 2
        assert rec.position_ms == 2 * 1000.0 / 16_000
        rec.close()

    def test_markers_positions(self, tmp_path: Path) -> None:
        rec = ChannelRecorder(tmp_path / "m.wav", 24_000)
        assert rec.mark("start") == 0.0
        rec.write(sine_pcm(300.0, 40, 24_000))  # 40 ms
        assert rec.mark("after_audio") == 40.0
        rec.write_silence(60)
        rec.write(sine_pcm(300.0, 20, 24_000))
        assert rec.mark("flush") == 120.0
        rec.close()
        assert rec.markers == [(0.0, "start"), (40.0, "after_audio"), (120.0, "flush")]

    def test_double_close_safe(self, tmp_path: Path) -> None:
        rec = ChannelRecorder(tmp_path / "d.wav", 16_000)
        rec.write_silence(10)
        rec.close()
        rec.close()


class TestJsonlEventSink:
    def test_emit_round_trip_order_and_extras(self, tmp_path: Path) -> None:
        path = tmp_path / "bus_events.jsonl"
        sink = JsonlEventSink(path)
        assert isinstance(sink, EventSink)

        sink.emit("audio_start", 100.0, speaker="agent", turn=1)
        sink.emit("user_speech", 250.4, speaker="user", turn=2, text="hello")
        sink.emit(
            "interrupted",
            900.0,
            speaker="agent",
            played_ms=400,
            unplayed_ms=350,
            reason="barge_in",  # extra field beyond the schema
        )
        sink.close()

        lines = path.read_text().splitlines()
        assert len(lines) == 3
        events = [BusEvent.model_validate_json(line) for line in lines]
        assert [e.type for e in events] == ["audio_start", "user_speech", "interrupted"]
        assert [e.timestamp_ms for e in events] == [
            100.0,
            250.4,
            900.0,
        ]  # sub-ms preserved (schema is float)
        assert events[1].text == "hello"
        assert events[2].played_ms == 400
        # Extra field preserved through the permissive model.
        assert json.loads(lines[2])["reason"] == "barge_in"
        assert events[2].reason == "barge_in"  # type: ignore[attr-defined]

    def test_double_close_safe(self, tmp_path: Path) -> None:
        sink = JsonlEventSink(tmp_path / "e.jsonl")
        sink.emit("audio_end", 5, speaker="user")
        sink.flush()
        sink.close()
        sink.close()


class TestTrialRecorder:
    def test_user_recording_lead_silence_then_append_only(self, tmp_path: Path) -> None:
        """record_user writes a one-time lead fill then appends back-to-back.

        Mid-stream clock advances must NOT produce gap-fill silence; MicStream's
        grid guarantee makes the user channel contiguous by construction.
        """
        clock = VirtualClock()
        rec = TrialRecorder(tmp_path / "aligned", clock)
        chunk = sine_pcm(220.0, 50, 16_000)

        clock.advance(100.0)
        rec.record_user(chunk)
        clock.advance(100.0)  # jitter ahead — must NOT insert zeros
        rec.record_user(chunk)
        rec.close()

        params, payload = read_wav(tmp_path / "aligned" / "user.wav")
        # 100 ms one-time lead + 50 ms audio + 50 ms audio (no mid-stream gap) = 200 ms = 3,200 frames
        assert params.nframes == 3_200
        silence_100ms = b"\x00" * (100 * 16 * 2)
        assert payload[: len(silence_100ms)] == silence_100ms
        # The two chunks land back-to-back with no silence between them.
        assert payload[len(silence_100ms) :] == chunk + chunk

    def test_end_to_end(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-001"
        rec = TrialRecorder(trial_dir, clock)

        user_pcm = sine_pcm(220.0, 200, 16_000)
        agent_pcm = sine_pcm(330.0, 300, 24_000)
        clock.advance(250.0)
        rec.record_user(user_pcm)
        rec.events.emit("audio_start", 0, speaker="agent", turn=0)
        rec.record_agent(agent_pcm, start_ms=0.0)
        flush_pos = rec.record_agent_flush()
        assert flush_pos == 300.0
        rec.events.emit("audio_end", 300, speaker="agent", turn=0)

        clock.advance(984.0)
        rec.close()
        rec.close()  # double-close safe

        for name in (
            "user.wav",
            "agent.wav",
            "conversation.wav",
            "bus_events.jsonl",
            "manifest.json",
        ):
            assert (trial_dir / name).exists()

        uparams, upayload = read_wav(trial_dir / "user.wav")
        aparams, apayload = read_wav(trial_dir / "agent.wav")
        cparams, cpayload = read_wav(trial_dir / "conversation.wav")
        assert uparams.framerate == 16_000
        assert aparams.framerate == 24_000
        assert cparams.framerate == 24_000
        assert cparams.nchannels == 2

        # Both channels aligned 1:1 on the wall clock to total duration 1234 ms
        assert uparams.nframes == 1234 * 16
        assert aparams.nframes == 1234 * 24
        assert cparams.nframes == 1234 * 24

        manifest = json.loads((trial_dir / "manifest.json").read_text())
        assert manifest["channels"]["user"]["duration_ms"] == 1234.0
        assert manifest["channels"]["user"]["sample_rate"] == 16_000
        assert manifest["channels"]["user"]["timeline_origin_ms"] == 0.0
        assert manifest["channels"]["agent"]["duration_ms"] == 1234.0
        assert manifest["channels"]["agent"]["markers"] == [[300.0, "flush"]]
        assert manifest["channels"]["conversation"]["filename"] == "conversation.wav"
        assert manifest["channels"]["conversation"]["channels"] == 2
        assert manifest["channels"]["conversation"]["sample_rate"] == 24_000
        assert manifest["events"]["count"] == 2
        assert manifest["bus_time_ms_at_close"] == 1234.0

        lines = (trial_dir / "bus_events.jsonl").read_text().splitlines()
        assert len(lines) == 2
        for line in lines:
            BusEvent.model_validate_json(line)

    def test_empty_session_generates_valid_stereo_master(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-empty"
        rec = TrialRecorder(trial_dir, clock)
        rec.close()

        cparams, cpayload = read_wav(trial_dir / "conversation.wav")
        assert cparams.framerate == 24_000
        assert cparams.nchannels == 2
        assert cparams.nframes == 0
        assert cpayload == b""

        manifest = json.loads((trial_dir / "manifest.json").read_text())
        assert manifest["channels"]["user"]["duration_ms"] == 0.0
        assert manifest["channels"]["agent"]["duration_ms"] == 0.0
        assert manifest["channels"]["conversation"]["duration_ms"] == 0.0

    def test_user_only_session_pads_agent_and_master(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-user-only"
        rec = TrialRecorder(trial_dir, clock)

        user_pcm = sine_pcm(220.0, 500, 16_000)
        rec.record_user(user_pcm)
        clock.advance(500.0)
        rec.close()

        uparams, upayload = read_wav(trial_dir / "user.wav")
        aparams, apayload = read_wav(trial_dir / "agent.wav")
        cparams, cpayload = read_wav(trial_dir / "conversation.wav")

        assert uparams.nframes == 500 * 16
        assert aparams.nframes == 500 * 24
        assert cparams.nframes == 500 * 24
        assert apayload == b"\x00" * (500 * 24 * 2)

    def test_agent_only_session_pads_user_and_master(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-agent-only"
        rec = TrialRecorder(trial_dir, clock)

        agent_pcm = sine_pcm(330.0, 400, 24_000)
        clock.advance(100.0)
        rec.record_agent(agent_pcm, start_ms=100.0)
        clock.advance(400.0)
        rec.close()

        uparams, upayload = read_wav(trial_dir / "user.wav")
        aparams, apayload = read_wav(trial_dir / "agent.wav")
        cparams, cpayload = read_wav(trial_dir / "conversation.wav")

        assert uparams.nframes == 500 * 16
        assert aparams.nframes == 500 * 24
        assert cparams.nframes == 500 * 24
        assert upayload == b"\x00" * (500 * 16 * 2)

    def test_rapid_consecutive_interruptions(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-rapid-bargein"
        rec = TrialRecorder(trial_dir, clock)

        # Turn 1: 300 ms audio cut at 100 ms
        agent_pcm_1 = sine_pcm(330.0, 100, 24_000)
        clock.advance(50.0)
        rec.record_agent(agent_pcm_1, start_ms=50.0)
        rec.record_agent_flush()

        # Turn 2: 400 ms audio cut at 150 ms
        agent_pcm_2 = sine_pcm(440.0, 150, 24_000)
        clock.advance(200.0)
        rec.record_agent(agent_pcm_2, start_ms=250.0)
        rec.record_agent_flush()

        clock.advance(200.0)
        rec.close()

        uparams, _ = read_wav(trial_dir / "user.wav")
        aparams, _ = read_wav(trial_dir / "agent.wav")
        cparams, _ = read_wav(trial_dir / "conversation.wav")

        # Total duration = 50 + 200 + 200 = 450 ms
        total_ms = 450.0
        assert uparams.nframes == int(total_ms * 16)
        assert aparams.nframes == int(total_ms * 24)
        assert cparams.nframes == int(total_ms * 24)


# ---------------------------------------------------------------------------
# Center-weighted mix + manifest format_version 2 (Task 6)
# ---------------------------------------------------------------------------

def test_master_is_center_weighted_not_hard_panned(tmp_path: Path) -> None:
    """conversation.wav uses a center-weighted mix (user 0.68L/0.34R, agent 0.34L/0.68R).

    A user-only span (agent silent) must appear on BOTH channels. The hard-panned
    old layout put user exclusively on the left channel (right would be 0), which
    this test rejects by requiring right-channel RMS > 0.3 * left-channel RMS.
    """
    clock = VirtualClock()
    trial_dir = tmp_path / "trial-mix"
    rec = TrialRecorder(trial_dir, clock)

    # User: 100 ms of constant amplitude 8000 at t=0 (16 kHz, 1600 frames).
    user_amp = 8000
    user_pcm = np.full(1600, user_amp, dtype=np.int16).tobytes()
    rec.record_user(user_pcm)

    # Agent: starts at 200 ms — silent for the entire user-only span.
    clock.advance(200.0)
    agent_pcm = sine_pcm(440.0, 100, 24_000)
    rec.record_agent(agent_pcm, start_ms=200.0)
    clock.advance(100.0)
    rec.close()

    with wave.open(str(trial_dir / "conversation.wav"), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)

    # Both voices must be audible on both channels overall.
    assert np.abs(frames[:, 0]).max() > 0 and np.abs(frames[:, 1]).max() > 0

    # User-only span: 1600 frames @ 16k resampled to 24k ≈ 2400 frames.
    # Use the interior (skip filter transients near boundaries).
    user_span = frames[100:2000]
    left_rms = np.sqrt(np.mean(user_span[:, 0].astype(np.float64) ** 2))
    right_rms = np.sqrt(np.mean(user_span[:, 1].astype(np.float64) ** 2))
    # Center-weighted: right ≈ 0.34 * user, left ≈ 0.68 * user → right/left ≈ 0.5.
    # Old hard-pan: right = 0 → ratio = 0. This assertion catches any regression.
    assert right_rms > 0.3 * left_rms


def test_manifest_has_format_version_2(tmp_path: Path) -> None:
    """manifest.json carries format_version: 2 as its first key."""
    clock = VirtualClock()
    rec = TrialRecorder(tmp_path, clock)
    rec.close()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["format_version"] == 2
    # format_version must be the first key in the serialised dict.
    first_key = next(iter(manifest))
    assert first_key == "format_version"


# ---------------------------------------------------------------------------
# Append-only contract (Task 2): record_user must not fill per-chunk gaps.
# ---------------------------------------------------------------------------

def test_clock_exact_origin_and_close_stamp(tmp_path: Path) -> None:
    """TrialRecorder constructed at nonzero clock time carries that time as the
    manifest timeline_origin_ms and computes bus_time_ms_at_close from audio
    extent (not from a post-stereo-generation clock read).

    Setup:
      * VirtualClock advanced to t=5000 ms before constructing the recorder.
      * 10 ms clock advance simulates mic/session connect time.
      * 100 ms user PCM written (lead = 10 ms + 100 ms audio → user.pos = 110 ms).
      * 200 ms agent PCM starting at bus time 5010 ms (agent.pos = 210 ms).
      * 200 ms clock advance to cover the agent extent (t=5210 ms at close).

    Expected:
      timeline_origin_ms == 5000.0 for both channels (construction time).
      total_duration_ms = max(session=210, user=110, agent=210) = 210 ms.
      bus_time_ms_at_close == 5000.0 + 210.0 = 5210.0.
    """
    clock = VirtualClock()
    clock.advance(5000.0)  # epoch at t=5000 ms

    trial_dir = tmp_path / "trial-t5000"
    rec = TrialRecorder(trial_dir, clock)
    assert rec.start_time_ms == 5000.0

    # Simulate 10 ms session-connect window before first mic chunk.
    clock.advance(10.0)  # t=5010
    user_pcm = sine_pcm(220.0, 100, SAMPLE_RATE_USER)
    rec.record_user(user_pcm)  # lead=10 ms silence + 100 ms audio → user.pos=110 ms

    # Write 200 ms of agent audio starting at bus time 5010 ms.
    agent_pcm = sine_pcm(330.0, 200, SAMPLE_RATE_AGENT)
    rec.record_agent(agent_pcm, start_ms=5010.0)  # target=10 ms, gap=10 ms, agent.pos=210 ms

    # Advance clock to cover the agent playout extent (210 ms from start).
    clock.advance(200.0)  # t=5210 → session_duration = 210 ms
    rec.close()

    manifest = json.loads((trial_dir / "manifest.json").read_text())

    # Both channel entries must carry the actual construction-time origin.
    assert manifest["channels"]["user"]["timeline_origin_ms"] == 5000.0, (
        f"user origin: expected 5000.0, got {manifest['channels']['user']['timeline_origin_ms']}"
    )
    assert manifest["channels"]["agent"]["timeline_origin_ms"] == 5000.0, (
        f"agent origin: expected 5000.0, got {manifest['channels']['agent']['timeline_origin_ms']}"
    )

    # total_duration_ms = max(session=210, user.pos=110, agent.pos=210) = 210 ms.
    # bus_time_ms_at_close = start_time_ms + total_duration_ms = 5000 + 210 = 5210.
    expected_close = 5000.0 + 210.0
    assert manifest["bus_time_ms_at_close"] == expected_close, (
        f"bus_time_ms_at_close: expected {expected_close}, got {manifest['bus_time_ms_at_close']}"
    )


def test_record_user_is_append_only_after_lead(tmp_path: Path) -> None:
    """record_user inserts silence only once (lead), never for mid-stream gaps.

    The MicStream grid guarantees wall-clock cadence and contiguity of uplink
    chunks, so subsequent calls must be back-to-back even when the wall clock
    has jittered ahead since the previous call.
    """
    clock = VirtualClock()
    rec = TrialRecorder(tmp_path, clock)
    clock.advance(1000.0)  # mic starts 1 s after recorder construction
    rec.record_user(b"\x01\x00" * 320)  # 20 ms @ 16 kHz
    clock.advance(37.0)  # wall clock jitters ahead — must NOT insert zeros
    rec.record_user(b"\x02\x00" * 320)
    rec.close()

    with wave.open(str(tmp_path / "user.wav"), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

    lead = 16000  # 1000 ms of leading silence, once
    assert np.all(frames[:lead] == 0)
    voiced = frames[lead : lead + 640]
    assert np.all(voiced[:320] == 1)
    assert np.all(voiced[320:] == 2)  # back-to-back: no mid-stream splice

