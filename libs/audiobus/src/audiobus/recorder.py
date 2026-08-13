"""Trial recorder: dual-channel WAV writers + the bus_events.jsonl log.

Spec §7.3 ("Records everything") and §7.5 (log streams). The user channel is
written post-perturbation — exactly the PCM the model heard, at 16 kHz. The
agent channel is written as played, at 24 kHz, with flush points marked so
drill-downs can show where a barge-in cut playout.

Position accounting is exact: every position is derived from the integer
number of frames written so far (``frames * 1000 / rate``), never from an
accumulating float. ``write_silence`` rounds the requested duration to the
nearest whole frame (Python ``round``, ties-to-even); at 16 kHz one frame is
0.0625 ms so the worst-case rounding error is ~31 µs per call and it never
accumulates.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from eval_schemas import BusEvent

from .types import (
    BYTES_PER_SAMPLE,
    SAMPLE_RATE_AGENT,
    SAMPLE_RATE_USER,
    Clock,
)

__all__ = ["ChannelRecorder", "JsonlEventSink", "TrialRecorder"]


class ChannelRecorder:
    """Streaming WAV writer for one channel (16-bit LE mono PCM).

    Frames are written incrementally; ``close()`` finalizes the RIFF header.
    Markers are (position_ms, label) pairs pinned to the exact write position
    at the time of the ``mark`` call.
    """

    def __init__(self, path: Path, sample_rate: int) -> None:
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.markers: list[tuple[float, str]] = []
        self._frames_written = 0
        self._closed = False
        self._wav = wave.open(str(self.path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(BYTES_PER_SAMPLE)
        self._wav.setframerate(sample_rate)

    @property
    def empty(self) -> bool:
        """True until the first write or write_silence call."""
        return self._frames_written == 0

    @property
    def position_ms(self) -> float:
        """Current write position in ms, derived from the exact frame count."""
        return self._frames_written * 1000.0 / self.sample_rate

    @property
    def duration_ms(self) -> float:
        return self.position_ms

    def write(self, pcm: bytes) -> None:
        """Append raw 16-bit LE mono PCM. Length must be frame-aligned."""
        if len(pcm) % BYTES_PER_SAMPLE:
            msg = f"PCM payload not frame-aligned: {len(pcm)} bytes"
            raise ValueError(msg)
        self._wav.writeframes(pcm)
        self._frames_written += len(pcm) // BYTES_PER_SAMPLE

    def write_silence(self, duration_ms: float) -> None:
        """Append zeros for ``duration_ms``, rounded to the nearest frame.

        Used to keep the WAV timeline aligned with the bus clock across gaps;
        the caller decides when a gap occurred.
        """
        frames = round(duration_ms * self.sample_rate / 1000.0)
        if frames <= 0:
            return
        self._wav.writeframes(b"\x00" * (frames * BYTES_PER_SAMPLE))
        self._frames_written += frames

    def mark(self, label: str) -> float:
        """Record a labeled marker at the current position; return position ms."""
        pos = self.position_ms
        self.markers.append((pos, label))
        return pos

    def close(self) -> None:
        """Finalize the WAV header. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._wav.close()


class JsonlEventSink:
    """EventSink writing one validated ``eval_schemas.BusEvent`` per line.

    Events are validated at emit time (fail fast on bad emitters) and written
    to a buffered handle in emit order; ``flush()`` forces them to disk.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.count = 0
        self._closed = False
        self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, event_type: str, timestamp_ms: float, /, **fields: Any) -> None:
        event = BusEvent(timestamp_ms=timestamp_ms, type=event_type, **fields)
        self._fh.write(event.model_dump_json(exclude_none=True) + "\n")
        self.count += 1

    def flush(self) -> None:
        if not self._closed:
            self._fh.flush()

    def close(self) -> None:
        """Flush and close the file. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._fh.close()


class TrialRecorder:
    """Façade owning all per-trial recording artifacts in one directory.

    Creates ``user.wav`` (16 kHz), ``agent.wav`` (24 kHz), ``conversation.wav``
    (24 kHz stereo master), and ``bus_events.jsonl``; on ``close()`` finalizes all
    and writes ``manifest.json`` describing them.
    """

    USER_WAV = "user.wav"
    AGENT_WAV = "agent.wav"
    CONVERSATION_WAV = "conversation.wav"
    EVENTS_JSONL = "bus_events.jsonl"
    MANIFEST_JSON = "manifest.json"

    def __init__(self, dir_path: Path, clock: Clock) -> None:
        self.dir_path = Path(dir_path)
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.start_time_ms = clock.now_ms()
        self._closed = False
        self.user = ChannelRecorder(self.dir_path / self.USER_WAV, SAMPLE_RATE_USER)
        self.agent = ChannelRecorder(self.dir_path / self.AGENT_WAV, SAMPLE_RATE_AGENT)
        self.events = JsonlEventSink(self.dir_path / self.EVENTS_JSONL)
        self.user_timeline_origin_ms: float = 0.0

    def record_user(self, pcm: bytes) -> None:
        """Append one post-chain uplink chunk.

        The MicStream grid guarantees wall-clock cadence and contiguity, so
        the user channel is a gapless 1:1 stream by construction. The only
        silence ever inserted is the one-time lead from recorder start to
        the first mic chunk (the session-connect window).
        """
        if self.user.empty:
            lead_ms = max(0.0, self.clock.now_ms() - self.start_time_ms)
            self.user.write_silence(lead_ms)
        self.user.write(pcm)

    def record_agent(self, pcm: bytes, start_ms: float | None = None) -> None:
        """Write agent PCM at its bus-clock position on the WAV timeline.

        Continuous 1:1 recording aligned to wall-clock onset t=0.
        """
        if start_ms is not None:
            target_position_ms = max(0.0, start_ms - self.start_time_ms)
        else:
            target_position_ms = max(0.0, self.clock.now_ms() - self.start_time_ms)
        gap_ms = target_position_ms - self.agent.position_ms
        if gap_ms > 0:
            self.agent.write_silence(gap_ms)
        self.agent.write(pcm)

    def record_agent_flush(self) -> float:
        """Mark a flush point on the agent channel; return its position ms.

        The playout module emits the ``interrupted`` bus event itself — this
        only pins the flush position in the agent WAV timeline.
        """
        return self.agent.mark("flush")

    def _generate_stereo_master(self) -> None:
        """Generate conversation.wav as a center-weighted real-time stereo master.

        Both voices appear in both ears via a fixed mix matrix:
        left  = 0.68 × user + 0.34 × agent
        right = 0.34 × user + 0.68 × agent

        This produces the sound of a call heard in the room rather than two
        hard-panned split tracks.  The user stream is resampled from 16 kHz
        to 24 kHz (3:2 polyphase) to match the agent channel's sample rate.
        """
        with wave.open(str(self.dir_path / self.USER_WAV), "rb") as wu:
            u_raw = wu.readframes(wu.getnframes())
        with wave.open(str(self.dir_path / self.AGENT_WAV), "rb") as wa:
            a_raw = wa.readframes(wa.getnframes())

        u_samples = np.frombuffer(u_raw, dtype=np.int16).astype(np.float64)
        a_samples = np.frombuffer(a_raw, dtype=np.int16)

        if len(u_samples) > 0:
            u_resampled = np.clip(np.rint(resample_poly(u_samples, 3, 2)), -32768, 32767).astype(np.int16)
        else:
            u_resampled = np.zeros(len(a_samples), dtype=np.int16)

        target_len = max(len(u_resampled), len(a_samples))
        if len(u_resampled) < target_len:
            u_resampled = np.pad(u_resampled, (0, target_len - len(u_resampled)))
        elif len(u_resampled) > target_len:
            u_resampled = u_resampled[:target_len]

        if len(a_samples) < target_len:
            a_samples = np.pad(a_samples, (0, target_len - len(a_samples)))
        elif len(a_samples) > target_len:
            a_samples = a_samples[:target_len]

        u = u_resampled.astype(np.float64)
        a = a_samples.astype(np.float64)
        # Listening master: both voices in both ears with mild separation —
        # what a call recorder in the room would capture, not two split
        # tracks. Samples are untouched apart from this fixed mix matrix.
        left = np.clip(np.rint(0.68 * u + 0.34 * a), -32768, 32767)
        right = np.clip(np.rint(0.34 * u + 0.68 * a), -32768, 32767)
        stereo_samples = (
            np.column_stack((left, right)).astype(np.int16).tobytes()
        )
        self._master_frames = len(left)
        with wave.open(str(self.dir_path / self.CONVERSATION_WAV), "wb") as wc:
            wc.setnchannels(2)
            wc.setsampwidth(BYTES_PER_SAMPLE)
            wc.setframerate(SAMPLE_RATE_AGENT)
            wc.writeframes(stereo_samples)

    def close(self) -> None:
        """Close all streams, generate conversation.wav, and write manifest.json.

        Safe to call twice.
        """
        if self._closed:
            return
        self._closed = True

        now_ms = self.clock.now_ms()  # captured once — no clock drift from stereo generation
        session_duration_ms = max(0.0, now_ms - self.start_time_ms)
        total_duration_ms = max(session_duration_ms, self.user.position_ms, self.agent.position_ms)

        gap_user = total_duration_ms - self.user.position_ms
        if gap_user > 0:
            self.user.write_silence(gap_user)

        gap_agent = total_duration_ms - self.agent.position_ms
        if gap_agent > 0:
            self.agent.write_silence(gap_agent)

        self.user.close()
        self.agent.close()
        self.events.close()

        self._generate_stereo_master()

        manifest = {
            "format_version": 2,
            "channels": {
                "user": {
                    **self._channel_entry(self.user, self.USER_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "agent": {
                    **self._channel_entry(self.agent, self.AGENT_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "conversation": {
                    "filename": self.CONVERSATION_WAV,
                    "sample_rate": SAMPLE_RATE_AGENT,
                    "duration_ms": getattr(self, "_master_frames", 0) * 1000.0 / SAMPLE_RATE_AGENT,
                    "channels": 2,
                },
            },
            "events": {"filename": self.EVENTS_JSONL, "count": self.events.count},
            "bus_time_ms_at_close": self.start_time_ms + total_duration_ms,
        }
        manifest_path = self.dir_path / self.MANIFEST_JSON
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _channel_entry(channel: ChannelRecorder, filename: str) -> dict[str, Any]:
        return {
            "filename": filename,
            "sample_rate": channel.sample_rate,
            "duration_ms": channel.duration_ms,
            "markers": [[pos, label] for pos, label in channel.markers],
        }
