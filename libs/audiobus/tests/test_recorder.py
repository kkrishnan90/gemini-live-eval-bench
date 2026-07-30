"""Tests for the trial recorder (spec §7.3 recording, §7.5 bus_events)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

from audiobus.recorder import ChannelRecorder, JsonlEventSink, TrialRecorder
from audiobus.types import EventSink, VirtualClock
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
    def test_user_recording_fills_bus_clock_gaps(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        rec = TrialRecorder(tmp_path / "aligned", clock)
        chunk = sine_pcm(220.0, 50, 16_000)

        clock.advance(100.0)
        rec.record_user(chunk)
        clock.advance(100.0)
        rec.record_user(chunk)
        rec.close()

        params, payload = read_wav(tmp_path / "aligned" / "user.wav")
        assert params.nframes == 2_400  # 50 ms audio + 50 ms gap + 50 ms audio
        assert payload[: len(chunk)] == chunk
        assert payload[len(chunk) : 2 * len(chunk)] == b"\x00" * len(chunk)
        assert payload[2 * len(chunk) :] == chunk

    def test_end_to_end(self, tmp_path: Path) -> None:
        clock = VirtualClock()
        trial_dir = tmp_path / "trial-001"
        rec = TrialRecorder(trial_dir, clock)

        user_pcm = sine_pcm(220.0, 200, 16_000)
        agent_pcm = sine_pcm(330.0, 300, 24_000)
        clock.advance(250.0)
        rec.record_user(user_pcm)
        rec.events.emit("audio_start", 0, speaker="agent", turn=0)
        rec.agent.write(agent_pcm)
        flush_pos = rec.record_agent_flush()
        assert flush_pos == 300.0
        rec.events.emit("audio_end", 300, speaker="agent", turn=0)

        clock.advance(984.0)
        rec.close()
        rec.close()  # double-close safe

        for name in ("user.wav", "agent.wav", "bus_events.jsonl", "manifest.json"):
            assert (trial_dir / name).exists()

        uparams, upayload = read_wav(trial_dir / "user.wav")
        aparams, apayload = read_wav(trial_dir / "agent.wav")
        assert (uparams.framerate, aparams.framerate) == (16_000, 24_000)
        assert upayload == user_pcm
        assert apayload == agent_pcm

        manifest = json.loads((trial_dir / "manifest.json").read_text())
        assert manifest["channels"]["user"]["duration_ms"] == 200.0
        assert manifest["channels"]["user"]["sample_rate"] == 16_000
        assert manifest["channels"]["user"]["timeline_origin_ms"] == 250.0
        assert manifest["channels"]["agent"]["duration_ms"] == 300.0
        assert manifest["channels"]["agent"]["markers"] == [[300.0, "flush"]]
        assert manifest["events"]["count"] == 2
        assert manifest["bus_time_ms_at_close"] == 1234.0

        lines = (trial_dir / "bus_events.jsonl").read_text().splitlines()
        assert len(lines) == 2
        for line in lines:
            BusEvent.model_validate_json(line)
