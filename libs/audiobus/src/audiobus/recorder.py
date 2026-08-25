"""Trial recorder: per-leg WAV writers + the bus_events.jsonl log.

Spec §7.3 ("Records everything") and §7.5 (log streams). The user channel is
written post-perturbation — the PCM recorded immediately before uplink send (delivery
unconfirmed during reconnect windows — see `uplink_delivery_unconfirmed` events), at 16 kHz.
The agent channel is written as played, at 24 kHz, with flush points marked so
drill-downs can show where a barge-in cut playout. v0.9.0 adds the downlink
scene (realism plan D-MASTER/D-DRY): ``agent_heard.wav`` records the raw agent
PCM through the caller-heard downlink rendering (24 kHz), and ``user_dry.wav``
records the pre-chain uplink TTS truth (16 kHz).

Position accounting is exact: every position is derived from the integer
number of frames written so far (``frames * 1000 / rate``), never from an
accumulating float. ``write_silence`` rounds the requested duration to the
nearest whole frame (Python ``round``, ties-to-even); at 16 kHz one frame is
0.0625 ms so the worst-case rounding error is ~31 µs per call and it never
accumulates.

Phase 2 (ACRE - Acoustic Continuity & Realism Engine):
- Comfort Noise / Ambient Room Tone generation: injects continuous low-level
  filtered room tone (-55 dBFS pink/brown/air noise) to eliminate guillotine
  digital silence while maintaining sample-rate consistency and timeline alignment.
- Binaural Spatial Crossfeed mixing: creates realistic binaural separation with
  interaural time delay (Δt = +0.4 ms) and crossfeed attenuation (0.35).
- Telephony bandpass filtering (300 Hz - 3400 Hz) with subtle warmth for
  deployment-faithful phone acoustics.
"""

from __future__ import annotations

import json
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from eval_schemas import BusEvent
from scipy.signal import butter, lfilter, resample_poly

from .types import (
    BYTES_PER_SAMPLE,
    SAMPLE_RATE_AGENT,
    SAMPLE_RATE_USER,
    Clock,
)

__all__ = [
    "DEFAULT_COMFORT_NOISE_DBFS",
    "ChannelRecorder",
    "JsonlEventSink",
    "TrialRecorder",
    "apply_telephony_filter",
]

DEFAULT_COMFORT_NOISE_DBFS: float = -55.0


def apply_telephony_filter(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE_AGENT
) -> np.ndarray:
    """Apply telephony bandpass (300 Hz to 3400 Hz) with subtle warmth.

    Passband: 300 - 3400 Hz (2nd-order Butterworth).
    Subtle warmth: low-mid emphasis around 400-600 Hz to emulate phone acoustics.
    """
    if len(samples) == 0:
        return samples
    nyquist = sample_rate / 2.0
    low = 300.0 / nyquist
    high = 3400.0 / nyquist
    b, a = butter(2, [low, high], btype="bandpass")
    filtered = lfilter(b, a, samples)
    # Subtle warmth: gentle low-mid coloring (1st-order lowpass at 600 Hz)
    bw, aw = butter(1, 600.0 / nyquist, btype="lowpass")
    warmth = lfilter(bw, aw, filtered)
    out = filtered + 0.12 * warmth
    return out


class ChannelRecorder:
    """Streaming WAV writer for one channel (16-bit LE mono PCM).

    Frames are written incrementally; ``close()`` finalizes the RIFF header.
    Markers are (position_ms, label) pairs pinned to the exact write position
    at the time of the ``mark`` call.

    Supports continuous comfort noise / ambient room tone generation on
    ``write_silence`` to prevent digital silence clamping.
    """

    def __init__(
        self,
        path: Path,
        sample_rate: int,
        comfort_noise_dbfs: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.comfort_noise_dbfs = comfort_noise_dbfs
        self.markers: list[tuple[float, str]] = []
        self._frames_written = 0
        self._closed = False
        self._wav = wave.open(str(self.path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(BYTES_PER_SAMPLE)
        self._wav.setframerate(sample_rate)

        # Comfort noise / ambient room tone filter state
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        nyquist = sample_rate / 2.0
        # 2nd-order bandpass 30 Hz - 500 Hz for warm room tone / air noise
        low_cut = min(30.0 / nyquist, 0.49)
        high_cut = min(500.0 / nyquist, 0.49)
        if low_cut >= high_cut:
            high_cut = min(0.49, low_cut * 2)
        self._noise_b, self._noise_a = butter(2, [low_cut, high_cut], btype="bandpass")
        self._noise_zi = np.zeros(max(len(self._noise_a), len(self._noise_b)) - 1)
        # Compute filter theoretical unit-variance response RMS for level calibration
        impulse = np.zeros(1024)
        impulse[0] = 1.0
        h = lfilter(self._noise_b, self._noise_a, impulse)
        self._filter_gain = max(float(np.sqrt(np.sum(h**2))), 1e-6)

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

    def write_silence(self, duration_ms: float, comfort_noise_dbfs: float | None = None) -> None:
        """Append comfort noise or zeros for ``duration_ms``, rounded to the nearest frame.

        Used to keep the WAV timeline aligned with the bus clock across gaps;
        the caller decides when a gap occurred. If ``comfort_noise_dbfs`` (or instance
        default ``self.comfort_noise_dbfs``) is set, continuous low-level filtered
        room tone is injected instead of digital zeros.
        """
        frames = round(duration_ms * self.sample_rate / 1000.0)
        if frames <= 0:
            return
        level_dbfs = (
            comfort_noise_dbfs if comfort_noise_dbfs is not None else self.comfort_noise_dbfs
        )
        if level_dbfs is None:
            self._wav.writeframes(b"\x00" * (frames * BYTES_PER_SAMPLE))
        else:
            target_rms = 32768.0 * (10.0 ** (level_dbfs / 20.0))
            raw_noise = self._rng.standard_normal(frames)
            filtered, self._noise_zi = lfilter(
                self._noise_b, self._noise_a, raw_noise, zi=self._noise_zi
            )
            # Scale to exact target RMS
            scaled = filtered * (target_rms / self._filter_gain)
            pcm_samples = np.clip(np.rint(scaled), -32768, 32767).astype(np.int16)
            self._wav.writeframes(pcm_samples.tobytes())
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

    Creates ``user.wav`` (16 kHz, post-chain uplink), ``user_dry.wav`` (16 kHz,
    pre-chain TTS truth), ``agent.wav`` (24 kHz, raw model audio as played),
    ``agent_heard.wav`` (24 kHz, raw agent PCM through the caller-heard
    downlink rendering), ``conversation.wav`` (24 kHz listening master — mono
    dual-leg sum by default, spatial/binaural crossfeed master with
    ``spatial_master`` / ``binaural_master``, or legacy stereo matrix with
    ``stereo_master``), and ``bus_events.jsonl``; on ``close()`` finalizes all
    and writes ``manifest.json`` describing them.
    """

    USER_WAV = "user.wav"
    AGENT_WAV = "agent.wav"
    AGENT_HEARD_WAV = "agent_heard.wav"
    USER_DRY_WAV = "user_dry.wav"
    CONVERSATION_WAV = "conversation.wav"
    EVENTS_JSONL = "bus_events.jsonl"
    MANIFEST_JSON = "manifest.json"
    FORMAT_VERSION = 3

    def __init__(
        self,
        dir_path: Path,
        clock: Clock,
        downlink_transform: Callable[[bytes], bytes] | None = None,
        stereo_master: bool = False,
        spatial_master: bool = False,
        binaural_master: bool = False,
        comfort_noise_dbfs: float | None = None,
        seed: int = 42,
    ) -> None:
        self.dir_path = Path(dir_path)
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.start_time_ms = clock.now_ms()
        self.downlink_transform = downlink_transform
        self.stereo_master = stereo_master
        self.spatial_master = spatial_master or binaural_master
        self.binaural_master = self.spatial_master
        self.comfort_noise_dbfs = comfort_noise_dbfs
        self.seed = seed
        self._closed = False
        self.user = ChannelRecorder(
            self.dir_path / self.USER_WAV,
            SAMPLE_RATE_USER,
            comfort_noise_dbfs=comfort_noise_dbfs,
            seed=seed,
        )
        self.agent = ChannelRecorder(
            self.dir_path / self.AGENT_WAV,
            SAMPLE_RATE_AGENT,
            comfort_noise_dbfs=comfort_noise_dbfs,
            seed=seed + 1,
        )
        self.agent_heard = ChannelRecorder(
            self.dir_path / self.AGENT_HEARD_WAV,
            SAMPLE_RATE_AGENT,
            comfort_noise_dbfs=comfort_noise_dbfs,
            seed=seed + 2,
        )
        self.user_dry = ChannelRecorder(
            self.dir_path / self.USER_DRY_WAV,
            SAMPLE_RATE_USER,
            comfort_noise_dbfs=comfort_noise_dbfs,
            seed=seed + 3,
        )
        self.events = JsonlEventSink(self.dir_path / self.EVENTS_JSONL)
        self.user_timeline_origin_ms: float = 0.0
        self._sealed_at_ms: float | None = None

    def rebase_start_time(self) -> None:
        """Start the audible recording clock now, before any channel audio.

        Native caller generation may quarantine and regenerate provider audio
        before the phone call has actually begun. Those pre-call attempts are
        harness setup, not conversational silence. Rebase is allowed exactly
        while every audio channel is empty; event-log timestamps remain on the
        trial clock and each manifest channel records this new timeline origin.
        """
        channels = (self.user, self.user_dry, self.agent, self.agent_heard)
        if any(not channel.empty for channel in channels):
            raise RuntimeError("cannot rebase recorder after audio has been written")
        self.start_time_ms = self.clock.now_ms()

    def seal_timeline(self) -> None:
        """Pin playback end before provider websocket teardown latency."""
        if self._sealed_at_ms is None:
            self._sealed_at_ms = self.clock.now_ms()

    def _write_user_channel(self, channel: ChannelRecorder, pcm: bytes) -> None:
        """Append one 16 kHz uplink-grid chunk after a one-time lead.

        ``MicStream`` is the sole timeline authority after its grid starts. If
        the event loop stalls, it catches up by emitting every missed grid
        chunk without sleeping. Padding the same wall-clock deficit here would
        count the stall twice, shift later caller turns forward, and create
        false overlap in ``conversation.wav``. Only the pre-grid connection
        lead is inferred from the clock; every later chunk is append-only.
        """
        expected_position_ms = max(0.0, self.clock.now_ms() - self.start_time_ms)
        if channel.empty:
            channel.write_silence(expected_position_ms)
        channel.write(pcm)

    def record_user(self, pcm: bytes) -> None:
        """Append one post-chain uplink chunk (see _write_user_channel)."""
        self._write_user_channel(self.user, pcm)

    def record_user_dry(self, pcm: bytes) -> None:
        """Append one PRE-chain uplink chunk to user_dry.wav (D-DRY).

        Same lead-once + wall-clock-honest placement as :meth:`record_user`;
        wire this to ``MicStream(on_raw=...)`` so both channels stay in lockstep.
        """
        self._write_user_channel(self.user_dry, pcm)

    def record_agent(self, pcm: bytes, start_ms: float | None = None) -> None:
        """Write agent PCM at its bus-clock position on the WAV timeline.

        Continuous 1:1 recording aligned to wall-clock onset t=0. The raw
        model audio lands in ``agent.wav`` verbatim; the caller-heard
        rendering (``downlink_transform``, or a verbatim mirror when absent)
        lands in ``agent_heard.wav`` on the identical timeline.
        """
        if start_ms is not None:
            target_position_ms = max(0.0, start_ms - self.start_time_ms)
        else:
            target_position_ms = max(0.0, self.clock.now_ms() - self.start_time_ms)
        gap_ms = target_position_ms - self.agent.position_ms
        if gap_ms > 0:
            self.agent.write_silence(gap_ms)
        self.agent.write(pcm)
        heard = pcm if self.downlink_transform is None else self.downlink_transform(pcm)
        gap_heard_ms = target_position_ms - self.agent_heard.position_ms
        if gap_heard_ms > 0:
            self.agent_heard.write_silence(gap_heard_ms)
        self.agent_heard.write(heard)

    def record_agent_flush(self) -> float:
        """Mark a flush point on the agent channels; return its position ms.

        The playout module emits the ``interrupted`` bus event itself — this
        only pins the flush position in the agent WAV timelines (raw and
        heard share the same timeline, so both get the marker).
        """
        pos = self.agent.mark("flush")
        self.agent_heard.mark("flush")
        return pos

    def _generate_master(self) -> None:
        """Generate conversation.wav, a diagnostic mono sum or stereo/spatial master.

        Default: MONO dual-leg sum — ``clip(user_resampled_to_24k +
        agent_heard)`` sample-wise. This is a diagnostic mono sum of two different
        listening perspectives (model-ear user leg + caller-ear agent leg); NOT
        a physically recordable signal.

        With ``spatial_master=True`` or ``binaural_master=True``:
        Binaural spatial crossfeed mixing with telephony bandpass (300-3400 Hz) and
        subtle warmth:
          Left  = S_agent + 0.35 * S_user(dt = +0.4 ms)
          Right = S_user  + 0.35 * S_agent(dt = +0.4 ms)

        With ``stereo_master=True``:
        Legacy center-weighted matrix:
          Left  = 0.68 * S_user + 0.34 * S_agent
          Right = 0.34 * S_user + 0.68 * S_agent

        The user stream is resampled from 16 kHz to 24 kHz (3:2 polyphase) to
        match the agent channel's sample rate; all mixing is clipping-safe.
        """
        with wave.open(str(self.dir_path / self.USER_WAV), "rb") as wu:
            u_raw = wu.readframes(wu.getnframes())
        with wave.open(str(self.dir_path / self.AGENT_HEARD_WAV), "rb") as wa:
            a_raw = wa.readframes(wa.getnframes())

        u_samples = np.frombuffer(u_raw, dtype=np.int16).astype(np.float64)
        a_samples = np.frombuffer(a_raw, dtype=np.int16)

        if len(u_samples) > 0:
            u_resampled = np.clip(np.rint(resample_poly(u_samples, 3, 2)), -32768, 32767).astype(
                np.int16
            )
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

        if self.spatial_master or self.binaural_master:
            u = u_resampled.astype(np.float64)
            a = a_samples.astype(np.float64)
            # Binaural spatial crossfeed mixing:
            # Left  = S_agent + 0.35 * S_user(dt = +0.4 ms)
            # Right = S_user  + 0.35 * S_agent(dt = +0.4 ms)
            delay_samples = max(1, round(0.4 * SAMPLE_RATE_AGENT / 1000.0))  # 10 samples at 24 kHz
            u_delayed = np.pad(u, (delay_samples, 0))[:target_len] if target_len > 0 else u
            a_delayed = np.pad(a, (delay_samples, 0))[:target_len] if target_len > 0 else a

            left = a + 0.35 * u_delayed
            right = u + 0.35 * a_delayed

            # Telephony bandpass filtering (300 Hz - 3400 Hz) with subtle warmth
            left_filtered = apply_telephony_filter(left, SAMPLE_RATE_AGENT)
            right_filtered = apply_telephony_filter(right, SAMPLE_RATE_AGENT)

            left_out = np.clip(np.rint(left_filtered), -32768, 32767)
            right_out = np.clip(np.rint(right_filtered), -32768, 32767)

            master_frames = np.column_stack((left_out, right_out)).astype(np.int16).tobytes()
            nchannels = 2
            self._master_frames = len(left_out)
        elif self.stereo_master:
            u = u_resampled.astype(np.float64)
            a = a_samples.astype(np.float64)
            # Legacy listening master: both voices in both ears with mild
            # separation. Samples are untouched apart from this fixed mix.
            left = np.clip(np.rint(0.68 * u + 0.34 * a), -32768, 32767)
            right = np.clip(np.rint(0.34 * u + 0.68 * a), -32768, 32767)
            master_frames = np.column_stack((left, right)).astype(np.int16).tobytes()
            nchannels = 2
            self._master_frames = len(left)
        else:
            mix = np.clip(
                np.rint(u_resampled.astype(np.float64) + a_samples.astype(np.float64)),
                -32768,
                32767,
            )
            master_frames = mix.astype(np.int16).tobytes()
            nchannels = 1
            self._master_frames = len(mix)

        with wave.open(str(self.dir_path / self.CONVERSATION_WAV), "wb") as wc:
            wc.setnchannels(nchannels)
            wc.setsampwidth(BYTES_PER_SAMPLE)
            wc.setframerate(SAMPLE_RATE_AGENT)
            wc.writeframes(master_frames)

    def close(self) -> None:
        """Close all streams, generate conversation.wav, and write manifest.json.

        Safe to call twice.
        """
        if self._closed:
            return
        self._closed = True

        # Resource/session teardown can take many seconds after the audible
        # call has ended. A sealed recorder excludes that non-conversation
        # wall time from every final playback channel.
        now_ms = self._sealed_at_ms if self._sealed_at_ms is not None else self.clock.now_ms()
        session_duration_ms = max(0.0, now_ms - self.start_time_ms)
        total_duration_ms = max(
            session_duration_ms,
            self.user.position_ms,
            self.agent.position_ms,
            self.agent_heard.position_ms,
            self.user_dry.position_ms,
        )

        for channel in (self.user, self.agent, self.agent_heard, self.user_dry):
            gap_ms = total_duration_ms - channel.position_ms
            if gap_ms > 0:
                channel.write_silence(gap_ms)
            channel.close()
        self.events.close()

        self._generate_master()

        manifest = {
            "format_version": self.FORMAT_VERSION,
            "channels": {
                "user": {
                    **self._channel_entry(self.user, self.USER_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "agent": {
                    **self._channel_entry(self.agent, self.AGENT_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "agent_heard": {
                    **self._channel_entry(self.agent_heard, self.AGENT_HEARD_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "user_dry": {
                    **self._channel_entry(self.user_dry, self.USER_DRY_WAV),
                    "timeline_origin_ms": self.start_time_ms,
                },
                "conversation": {
                    "filename": self.CONVERSATION_WAV,
                    "sample_rate": SAMPLE_RATE_AGENT,
                    "duration_ms": getattr(self, "_master_frames", 0) * 1000.0 / SAMPLE_RATE_AGENT,
                    "channels": 2
                    if (self.stereo_master or self.spatial_master or self.binaural_master)
                    else 1,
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
