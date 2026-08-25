"""Uphill perturbation chain (spec §11).

The chain sits between the chunker and the pacer's `send` callable: every
uphill chunk is folded through the ordered stages before it reaches the Live
session, so the user-channel recording reflects what the model actually heard.

Phase 11: the real acoustic stages live here.

Stage order: ROOM (matched-IR convolution of the voice, C3 — or legacy
early-reflection taps) → NOISE (fixed-level acoustic bed; optionally the C2
dynamic event scene) → AGC (ONE single-channel gain over voice + bed, like a
real phone) → MIC_CHANNEL (band-limiting + room-tone floor) → DEGRADATION
(the line: codec transcoding [μ-law / AMR-WB], chunk drops / burst packet loss
with PLC, cellular/VoIP jitter, optional ±3 dB volume fluctuation G1 last) → pacer.
The AGC sits after the noise because a caller's phone AGC only ever sees the whole mix;
its noise-floor-adaptive gate keeps it from chasing the bed, so vocal effort
(Lombard) now measurably changes the delivered SNR instead of being
renormalized away before mixing.

The chain-level axes are noise + degradation. The remaining spec axes are
*directives*, not audio transforms — accent (a TTS voice profile), behavior
(a persona override) and barge-in (a turn-policy hook) — and are returned by
:func:`chain_and_directives` for the trial worker to wire up.
"""

from __future__ import annotations

import os
import random
import wave
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

import numpy as np
from eval_schemas import BargeInSpec, PerturbationSpec
from scipy.signal import resample_poly

from audiobus.types import PerturbationStage

_INT16_MIN = -32768
_INT16_MAX = 32767

#: Fixed reference speech RMS used to set the noise-bed level (linear int16
#: units): -20 dBFS, a typical conversational speech level. See NoiseStage.
SPEECH_REF_RMS_DEFAULT = 32768.0 * 10.0 ** (-20.0 / 20.0)

#: Environment variable overriding the default noise-bed directory.
NOISE_DIR_ENV = "AUDIOBUS_NOISE_DIR"


class PerturbationChain:
    """Ordered fold of PerturbationStage instances. Empty chain = identity."""

    def __init__(self, stages: Iterable[PerturbationStage] = ()) -> None:
        self.stages: list[PerturbationStage] = list(stages)

    def transform(self, chunk: bytes) -> bytes:
        for stage in self.stages:
            chunk = stage.transform(chunk)
        return chunk

    def reset(self) -> None:
        """Reset every stage (called at trial start; stages may be stateful)."""
        for stage in self.stages:
            stage.reset()


class NoopStage:
    """Identity stage; useful as a placeholder and in tests."""

    def transform(self, chunk: bytes) -> bytes:
        return chunk

    def reset(self) -> None:
        pass


class GainStage:
    """Apply a fixed gain in dB to int16 PCM, clipping-safe.

    The one real reference stage in Phase 1: proves the chain composes
    (ordering matters once clipping is involved) without needing noise assets.
    """

    def __init__(self, db: float) -> None:
        self.db = db
        self._scale = 10.0 ** (db / 20.0)

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        scaled = np.clip(np.rint(samples * self._scale), _INT16_MIN, _INT16_MAX)
        return scaled.astype(np.int16).tobytes()

    def reset(self) -> None:
        pass


# ---------------------------------------------------------- capture scene


class NoiseFloorTracker:
    """Slow minimum-statistics estimate of the ambient floor from chunk RMS.

    Falls instantly onto any quieter chunk (min-tracking attack) and rises
    back toward louder chunks with a ~``RELEASE_S`` time constant (release),
    so speech bursts lift the estimate only slightly while pauses pin it to
    the bed/silence level. Fully deterministic; ``reset()`` unprimes it.
    """

    RELEASE_S = 2.0

    def __init__(self, sample_rate: int = 16_000) -> None:
        self._sample_rate = float(sample_rate)
        self.reset()

    @property
    def floor_rms(self) -> float:
        """Current floor estimate in linear int16 units."""
        return self._floor_rms

    def gate_rms(self) -> float:
        """Adaptation gate level: chunk RMS must exceed floor + GATE_MARGIN_DB."""
        return self._floor_rms * 10.0 ** (AgcStage.GATE_MARGIN_DB / 20.0)

    def observe(self, rms_value: float, n_samples: int) -> float:
        if not self._primed or rms_value < self._floor_rms:
            self._floor_rms = rms_value
            self._primed = True
        else:
            alpha = min(1.0, n_samples / (self.RELEASE_S * self._sample_rate))
            self._floor_rms += (rms_value - self._floor_rms) * alpha
        return self._floor_rms

    def reset(self) -> None:
        self._floor_rms = 0.0
        self._primed = False


class AgcStage:
    """Speech-referenced mic gain — ONE single-channel AGC over voice+world.

    Sits AFTER RoomStage/NoiseStage in the chain (a phone's AGC sees only the
    whole mix). Nudges gated chunks toward −20 dBFS: at most ±0.5 dB per
    chunk, bounded to ±12 dB total. Adaptation runs ONLY on chunks whose RMS
    clears the :class:`NoiseFloorTracker` floor + ``GATE_MARGIN_DB`` — through
    bed-only chunks the gain is frozen, so the AGC cannot chase the noise bed
    and the fixed-reference bed SNR survives; a quieter or louder caller
    therefore reaches the model at correspondingly lower/higher SNR (Lombard
    vocal effort is no longer renormalized away before mixing).
    """

    TARGET_RMS = 32768.0 * 10.0 ** (-20.0 / 20.0)
    GATE_MARGIN_DB = 6.0
    MAX_GAIN_DB = 12.0
    STEP_DB = 0.5

    def __init__(self, sample_rate: int = 16_000) -> None:
        self._tracker = NoiseFloorTracker(sample_rate)
        self._gain_db = 0.0

    @property
    def gain_db(self) -> float:
        """Current applied gain in dB (bounded to ±MAX_GAIN_DB)."""
        return self._gain_db

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        rms = float(np.sqrt(np.mean(x**2)))
        self._tracker.observe(rms, x.size)
        if rms > self._tracker.gate_rms():
            applied = rms * 10.0 ** (self._gain_db / 20.0)
            err_db = 20.0 * np.log10(self.TARGET_RMS / max(applied, 1e-9))
            step = float(np.clip(err_db, -self.STEP_DB, self.STEP_DB))
            self._gain_db = float(
                np.clip(self._gain_db + step, -self.MAX_GAIN_DB, self.MAX_GAIN_DB)
            )
        out = np.clip(np.rint(x * 10.0 ** (self._gain_db / 20.0)), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._tracker.reset()
        self._gain_db = 0.0


class RoomStage:
    """The caller's voice exists in a small space around the mic.

    Two modes, selected by how the stage is constructed:

    - **Matched-IR convolution (C3)**: when the chain builder passes both a
      known ``environment`` and an ``ir_wet_mix`` in [0.10, 0.30] (drawn from
      the chain seed — the "proximity persona": a higher wet mix reads as a
      caller sitting farther back), the voice is convolved with a synthesized
      environment-matched impulse response: exponentially decaying filtered
      noise whose RT60 follows :attr:`RT60_S` (cafe 0.35 s, crowd-chatter
      0.45 s, street/traffic-india 0.6 s, office 0.3 s). The IR seed derives
      deterministically from the chain seed + environment name. Streaming uses
      scipy's transposed-direct-form state carry, so chunked filtering is
      bit-identical to one-shot filtering.
    - **Legacy sparse taps**: any construction without ``ir_wet_mix`` keeps
      the original FIR early-reflection taps (per-environment tap tables),
      and unknown environments always fall back to them.

    The noise bed is NOT run through this stage (beds are real room
    recordings already); only the voice is.
    """

    TAPS_MS = (13.0, 23.0, 37.0)
    GAINS = (0.22, 0.13, 0.07)

    #: environment → (tap delays ms, tap gains); deterministic constants.
    ENVIRONMENTS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
        "cafe": ((8.0, 15.0, 24.0, 36.0, 52.0), (0.20, 0.16, 0.11, 0.06, 0.03)),
        "crowd-chatter": ((7.0, 13.0, 20.0, 30.0, 44.0), (0.21, 0.17, 0.12, 0.07, 0.04)),
        "office": ((11.0, 21.0, 39.0, 61.0), (0.19, 0.12, 0.07, 0.04)),
        "street": ((14.0, 31.0, 63.0, 99.0), (0.20, 0.12, 0.06, 0.03)),
        "traffic-india": ((17.0, 35.0, 73.0, 117.0), (0.21, 0.13, 0.07, 0.03)),
    }

    #: environment → RT60 seconds of the synthesized matched reverb IR (C3).
    RT60_S: dict[str, float] = {
        "cafe": 0.35,
        "crowd-chatter": 0.45,
        "street": 0.6,
        "traffic-india": 0.6,
        "office": 0.3,
    }

    def __init__(
        self,
        sample_rate: int = 16_000,
        environment: str | None = None,
        *,
        ir_wet_mix: float | None = None,
        ir_seed: int = 0,
    ) -> None:
        if environment is not None and environment not in self.ENVIRONMENTS:
            known = ", ".join(sorted(self.ENVIRONMENTS))
            raise ValueError(f"unknown room environment {environment!r} (known: {known})")
        self.environment = environment
        taps_ms, gains = self.ENVIRONMENTS.get(environment, (self.TAPS_MS, self.GAINS))
        self._delays = [int(sample_rate * t / 1000.0) for t in taps_ms]
        self._gains = gains
        self._max_delay = max(self._delays)
        self._hist = np.zeros(self._max_delay, dtype=np.float64)
        self._wet_mix = float(ir_wet_mix) if ir_wet_mix is not None else None
        self._ir: np.ndarray | None = None
        self._zi_ir = np.zeros(0)
        if self._wet_mix is not None and environment in self.RT60_S:
            # env-name salt keeps environments distinct under one trial seed;
            # crc32 (not hash()) so derivation is stable across interpreter runs.
            ir_seed_env = int(ir_seed) ^ crc32(environment.encode("utf-8"))
            self._ir = _synthesize_room_ir(self.RT60_S[environment], sample_rate, ir_seed_env)
            self._zi_ir = np.zeros(self._ir.size - 1)

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        if self._ir is not None:
            from scipy.signal import lfilter

            wet, self._zi_ir = lfilter(self._ir, np.array([1.0]), x, zi=self._zi_ir)
            y = (1.0 - self._wet_mix) * x + self._wet_mix * wet
        else:
            buf = np.concatenate([self._hist, x])
            y = x.copy()
            for d, g in zip(self._delays, self._gains, strict=True):
                y += g * buf[len(buf) - len(x) - d : len(buf) - d]
            self._hist = buf[-self._max_delay :]
        out = np.clip(np.rint(y), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._hist = np.zeros(self._max_delay, dtype=np.float64)
        if self._ir is not None:
            self._zi_ir = np.zeros(self._ir.size - 1)


def _synthesize_room_ir(rt60_s: float, sample_rate: int, seed: int) -> np.ndarray:
    """Environment-matched reverb IR: exponentially decaying filtered noise.

    White noise is low-passed (~4 kHz spectral tilt, diffuse-field like),
    multiplied by an exponential decay reaching −60 dB exactly at ``rt60_s``
    (the RT60 definition), and power-normalized to unit L2 norm so the wet
    path carries roughly the dry level regardless of IR length.
    """
    from scipy.signal import butter, lfilter

    rng = np.random.default_rng(seed)
    n = max(int(sample_rate * rt60_s), 2)
    noise = rng.standard_normal(n)
    b, a = butter(2, min(4000.0 / (sample_rate / 2.0), 0.9), "lowpass")
    x = lfilter(b, a, noise)
    t = np.arange(n) / sample_rate
    x *= np.exp(-(np.log(1000.0) / rt60_s) * t)
    norm = float(np.sqrt(np.sum(x * x)))
    return x / norm if norm > 0.0 else x


class MicChannelStage:
    """One shared capture channel for voice + environment.

    Band-limiting via Butterworth IIRs with filter state carried across
    chunks (no per-chunk edge artifacts):

    - ``band="telephony"`` (default): 4th-order high-pass 300 Hz + low-pass
      3400 Hz — the classic phone channel.
    - ``band="wideband"``: the original 2nd-order 90 Hz–7 kHz response.

    A faint seeded comfort floor of LOW-PASSED ROOM-TONE-SHAPED noise at
    −60 dBFS (one-pole lowpass on the RNG output, level-normalized per
    chunk, added after the band filters so its level is exact) replaces the
    old white-gaussian hiss: 'silence' now reads as room-quiet air, not
    digital black or tape hiss. Placed AFTER NoiseStage: voice and bed leave
    the chain wearing the same microphone fingerprint — the glue that makes
    the bed read as the caller's environment instead of an overlaid track.
    """

    COMFORT_DBFS = -60.0

    def __init__(
        self,
        seed: int = 0,
        sample_rate: int = 16_000,
        band: str = "telephony",
    ) -> None:
        from scipy.signal import butter

        if band == "telephony":
            self._b_hp, self._a_hp = butter(4, 300.0 / (sample_rate / 2.0), "highpass")
            self._b_lp, self._a_lp = butter(4, 3400.0 / (sample_rate / 2.0), "lowpass")
        elif band == "wideband":
            self._b_hp, self._a_hp = butter(2, 90.0 / (sample_rate / 2.0), "highpass")
            self._b_lp, self._a_lp = butter(2, 7000.0 / (sample_rate / 2.0), "lowpass")
        else:
            raise ValueError(f"band must be 'telephony' or 'wideband', got {band!r}")
        # one-pole lowpass (~250 Hz) shaping white RNG output into room tone
        alpha = 1.0 - float(np.exp(-2.0 * np.pi * 250.0 / sample_rate))
        self._tone_b = np.array([alpha])
        self._tone_a = np.array([1.0, -(1.0 - alpha)])
        self._seed = seed
        self._comfort = 32768.0 * 10.0 ** (self.COMFORT_DBFS / 20.0)
        self.reset()

    def transform(self, chunk: bytes) -> bytes:
        from scipy.signal import lfilter

        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        y, self._zi_hp = lfilter(self._b_hp, self._a_hp, x, zi=self._zi_hp)
        y, self._zi_lp = lfilter(self._b_lp, self._a_lp, y, zi=self._zi_lp)
        raw = self._rng.standard_normal(x.size)
        tone, self._zi_tone = lfilter(self._tone_b, self._tone_a, raw, zi=self._zi_tone)
        tone *= self._comfort / max(float(np.sqrt(np.mean(tone**2))), 1e-12)
        out = np.clip(np.rint(y + tone), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._zi_hp = np.zeros(max(len(self._a_hp), len(self._b_hp)) - 1)
        self._zi_lp = np.zeros(max(len(self._a_lp), len(self._b_lp)) - 1)
        self._zi_tone = np.zeros(max(len(self._tone_a), len(self._tone_b)) - 1)
        self._rng = np.random.default_rng(self._seed)


# -------------------------------------------------------------- noise axis


def load_bed(path: str | Path) -> bytes:
    """Load a noise bed: 16-bit mono WAV → 16 kHz 16-bit LE mono PCM bytes.

    Beds recorded at another sample rate are resampled via the same
    polyphase path as uphill TTS audio (`uplink.resample_to_16k`).
    """
    from audiobus.uplink import resample_to_16k

    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1:
            raise ValueError(f"noise bed {path} must be mono, got {w.getnchannels()} channels")
        if w.getsampwidth() != 2:
            raise ValueError(f"noise bed {path} must be 16-bit PCM, got width {w.getsampwidth()}")
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()
    return resample_to_16k(pcm, rate)


def _near_field_process(bed: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Near-field bed coloration (C3): presence shelf + pre-delay.

    A gentle boost of +2..4 dB (seeded) restricted to the 1–4 kHz presence
    band (bandpassed copy added back), then an 8 ms pre-delay so the bed
    reads as arriving from slightly beyond the mic instead of in-head.
    """
    from scipy.signal import butter, lfilter

    shelf_db = float(rng.uniform(2.0, 4.0))
    nyq = sample_rate / 2.0
    b, a = butter(2, [1000.0 / nyq, 4000.0 / nyq], "bandpass")
    shaped = bed + lfilter(b, a, bed) * (10.0 ** (shelf_db / 20.0))
    predelay = int(round(NoiseStage.PREDELAY_S * sample_rate))
    return np.concatenate([np.zeros(predelay), shaped[: shaped.size - predelay]])


def _stitch_nonrepeating_base(
    source: np.ndarray, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """≥8-minute base stitched from randomly ordered crossfaded segments (C2).

    Segment starts/lengths are drawn seeded-uniform; adjacent segments are
    forced apart by at least half a segment so the stitch never repeats the
    same material back-to-back, and consecutive pieces overlap through a
    linear crossfade — no loop point exists anywhere in the result.
    """
    xf = int(round(NoiseStage.XFADE_S * sample_rate))
    min_len = min(int(NoiseStage.SEGMENT_MIN_S * sample_rate), source.size)
    max_len = min(int(NoiseStage.SEGMENT_MAX_S * sample_rate), source.size)
    target = int(round((NoiseStage.MIN_BASE_S + NoiseStage.XFADE_S) * sample_rate))
    pieces: list[tuple[int, int]] = []
    total = 0
    prev_start = -(10**9)
    while total < target:
        length = int(rng.integers(min_len, max_len + 1))
        start = prev_start
        for _ in range(12):  # bounded re-draw: avoid back-to-back repetition
            start = int(rng.integers(0, source.size - length + 1))
            if abs(start - prev_start) >= max(length // 2, 1):
                break
        pieces.append((start, length))
        total += length - (xf if len(pieces) > 1 else 0)
        prev_start = start
    out_len = sum(length for _, length in pieces) - xf * (len(pieces) - 1)
    out = np.zeros(out_len, dtype=np.float64)
    pos = 0
    for k, (start, length) in enumerate(pieces):
        seg = source[start : start + length]
        if k == 0:
            out[:length] = seg
            pos = length
            continue
        ov = min(xf, length)
        out[pos - ov : pos] *= np.linspace(1.0, 0.0, ov)
        out[pos - ov : pos] += seg[:ov] * np.linspace(0.0, 1.0, ov)
        rest = length - ov
        out[pos : pos + rest] += seg[ov:]
        pos += rest
    return out


def _extract_event_bursts(bed: np.ndarray, sample_rate: int) -> list[np.ndarray]:
    """Top ~12 highest-crest-factor bursts from the source bed (C2 events).

    A 20 ms-frame analysis flags frames whose peak exceeds the local median
    RMS (±5 s window) by ≥10 dB; contiguous flagged frames are bridged into
    bursts, ranked by crest factor (burst peak / burst RMS) with mild
    non-maximum suppression against already-picked spans, and edge-faded to
    click-safe event samples.
    """
    from scipy.ndimage import median_filter

    hop = int(round(NoiseStage.FRAME_S * sample_rate))
    n_frames = bed.size // hop
    if n_frames == 0:
        return []
    frames = bed[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    frame_peak = np.max(np.abs(frames), axis=1)
    win = 2 * int(round(NoiseStage.MEDIAN_WIN_S / NoiseStage.FRAME_S)) + 1
    floor = np.maximum(median_filter(frame_rms, size=win, mode="nearest"), 1e-9)
    mask = frame_peak > floor * 10.0 ** (NoiseStage.EVENT_THRESHOLD_DB / 20.0)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    bridge = int(round(NoiseStage.BRIDGE_S / NoiseStage.FRAME_S))
    runs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev <= bridge + 1:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))
    candidates: list[tuple[float, int, int]] = []
    for f_start, f_end in runs:
        s = f_start * hop
        e = min((f_end + 1) * hop, bed.size)
        dur = e - s
        if not (
            int(NoiseStage.EVENT_MIN_S * sample_rate)
            <= dur
            <= int(NoiseStage.EVENT_MAX_S * sample_rate)
        ):
            continue
        seg = bed[s:e]
        seg_rms = float(np.sqrt(np.mean(seg**2)))
        if seg_rms <= 0.0:
            continue
        crest = float(frame_peak[f_start : f_end + 1].max()) / seg_rms
        candidates.append((crest, s, e))
    candidates.sort(key=lambda c: c[0], reverse=True)
    picked: list[tuple[int, int]] = []
    for _, s, e in candidates:
        if len(picked) >= NoiseStage.EVENT_TOP_N:
            break
        span = max(e - s, 1)
        if any(max(0, min(e, pe) - max(s, ps)) / max(span, pe - ps, 1) > 0.3 for ps, pe in picked):
            continue
        picked.append((s, e))
    fade = int(round(NoiseStage.EVENT_FADE_S * sample_rate))
    events: list[np.ndarray] = []
    for s, e in picked:
        wave_ = bed[s:e].copy()
        f = min(fade, wave_.size // 2)
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(f) / f)) if f > 0 else np.zeros(0)
        wave_[:f] *= ramp
        wave_[wave_.size - f :] *= ramp[::-1]
        events.append(wave_)
    return events


class NoiseStage:
    """Continuous noise bed mixed under the user channel (spec §11.2).

    SNR reference choice: the bed gain is computed ONCE against a FIXED
    reference speech RMS (default −20 dBFS, or the caller-measured RMS of the
    trial's TTS output via ``speech_ref_rms``), NOT adaptively per chunk.
    Per-chunk adaptive SNR would pump the noise floor — the bed would drop to
    −inf during user silence, which defeats the whole point of §11.2: steady
    noise *through* silence is exactly what stresses the agent's VAD
    end-of-speech detection. With a fixed reference the bed is continuous and
    constant-level across utterance chunks and SilenceKeeper chunks alike.

    The bed position persists across ``transform()`` calls (the bed continues
    seamlessly from chunk to chunk, looping); ``reset()`` rewinds to the
    stage's start position. ``start_offset_samples`` gives the trial its own
    bed phase — the chain builder derives it deterministically from
    ``spec.seed``, so same-seed replays are identical while different trials
    no longer all start from bed sample 0.

    **Dynamic event beds** (``dynamic_events=True``, C2/F2): instead of the
    short looped source, the stage builds a ≥8-minute non-repeating base by
    concatenating randomly-ordered crossfaded segments of the source, colors
    it with near-field processing (presence shelf + 8 ms pre-delay), and
    schedules the top ~12 highest-crest bursts detected in the source as
    Poisson-style replay events (mean one per 25 s). Each event's gain puts
    its peak within [speech_ref_rms × 1.0 … ×0.5] — momentarily louder than
    or comparable to speech, i.e. VAD-provocative (F2). Everything derives
    from ``seed``: same seed → identical audio; ``reset()`` rewinds both the
    base position and the event timeline cleanly.
    """

    SAMPLE_RATE = 16_000

    #: dynamic-bed construction constants (C2/F2).
    MIN_BASE_S = 480.0  # ≥8 minutes of non-repeating base
    SEGMENT_MIN_S = 15.0
    SEGMENT_MAX_S = 25.0
    XFADE_S = 0.5
    PREDELAY_S = 0.008
    FRAME_S = 0.020  # burst-analysis frame (also the chunk granularity)
    MEDIAN_WIN_S = 5.0  # local-median window for the crest threshold
    BRIDGE_S = 0.06  # gaps ≤ this between flagged frames merge into one burst
    EVENT_THRESHOLD_DB = 10.0  # frame peak over local median RMS
    EVENT_TOP_N = 12
    EVENT_MIN_S = 0.08
    EVENT_MAX_S = 1.5
    EVENT_FADE_S = 0.010
    EVENT_MEAN_INTERVAL_S = 25.0  # Poisson mean inter-arrival time

    def __init__(
        self,
        bed_pcm_16k: bytes,
        snr_db: float,
        *,
        speech_ref_rms: float | None = None,
        start_offset_samples: int = 0,
        dynamic_events: bool = False,
        seed: int = 0,
    ) -> None:
        bed = np.frombuffer(bed_pcm_16k, dtype=np.int16).astype(np.float64)
        if bed.size == 0:
            raise ValueError("noise bed is empty")
        bed_rms = float(np.sqrt(np.mean(bed**2)))
        if bed_rms == 0.0:
            raise ValueError("noise bed is pure silence (zero RMS)")
        self.snr_db = snr_db
        ref = SPEECH_REF_RMS_DEFAULT if speech_ref_rms is None else float(speech_ref_rms)
        self._ref_rms = ref
        self._dynamic = bool(dynamic_events)
        self._events: list[tuple[int, np.ndarray]] = []
        self._t_abs = 0
        self._ev_i = 0
        if not self._dynamic:
            # target bed RMS so that ref / bed_rms == snr_db (legacy path)
            self._bed = bed * (ref / (10.0 ** (snr_db / 20.0)) / bed_rms)
            self._start = int(start_offset_samples) % self._bed.size
            self._pos = self._start
            return
        rng_stitch, rng_sched, rng_shelf = (
            np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)
        )
        processed = _near_field_process(bed, self.SAMPLE_RATE, rng_shelf)
        base = _stitch_nonrepeating_base(processed, self.SAMPLE_RATE, rng_stitch)
        base_rms = float(np.sqrt(np.mean(base**2)))
        self._bed = base * (ref / (10.0 ** (snr_db / 20.0)) / base_rms)
        self._start = int(start_offset_samples) % self._bed.size
        self._pos = self._start
        bursts = _extract_event_bursts(bed, self.SAMPLE_RATE)
        peaks = [float(np.max(np.abs(w))) for w in bursts]
        t_samples = 0.0
        while bursts:
            t_samples += float(rng_sched.exponential(self.EVENT_MEAN_INTERVAL_S)) * self.SAMPLE_RATE
            if t_samples >= self._bed.size:
                break
            k = int(rng_sched.integers(0, len(bursts)))
            target = ref * 10.0 ** (rng_sched.uniform(-6.0, 0.0) / 20.0)
            target *= 10.0 ** (rng_sched.uniform(-0.5, 0.5) / 20.0)
            target = float(np.clip(target, ref * 0.5, ref * 1.05))
            self._events.append((int(t_samples), bursts[k] * (target / max(peaks[k], 1.0))))

    @property
    def base_duration_s(self) -> float:
        """Duration of the mixed bed (stitched base when dynamic), seconds."""
        return self._bed.size / self.SAMPLE_RATE

    @property
    def scheduled_events(self) -> list[tuple[int, float]]:
        """Dynamic mode: [(timeline sample, event peak)] for inspection/tests."""
        return [(start, float(np.max(np.abs(w)))) for start, w in self._events]

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        if self._dynamic:
            n = samples.size
            t0 = self._t_abs
            idx = (self._start + t0 + np.arange(n)) % self._bed.size
            mix = samples + self._bed[idx]
            t1 = t0 + n
            while self._ev_i < len(self._events):
                start, wave_ = self._events[self._ev_i]
                if start + wave_.size > t0:
                    break
                self._ev_i += 1
            for j in range(self._ev_i, len(self._events)):
                start, wave_ = self._events[j]
                if start >= t1:
                    break
                lo = max(start, t0)
                hi = min(start + wave_.size, t1)
                mix[lo - t0 : hi - t0] += wave_[lo - start : hi - start]
            self._t_abs = t1
        else:
            idx = (self._pos + np.arange(samples.size)) % self._bed.size
            self._pos = int((self._pos + samples.size) % self._bed.size)
            mix = samples + self._bed[idx]
        return np.clip(np.rint(mix), _INT16_MIN, _INT16_MAX).astype(np.int16).tobytes()

    def reset(self) -> None:
        if self._dynamic:
            self._t_abs = 0
            self._ev_i = 0
        else:
            self._pos = self._start


# --------------------------------------------------------- degradation axis


def _resample(samples: np.ndarray, up: int, down: int) -> np.ndarray:
    """Polyphase resample float64 samples by the exact ratio up/down."""
    return np.asarray(resample_poly(samples, up, down), dtype=np.float64)


def mulaw_encode(samples: np.ndarray) -> np.ndarray:
    """G.711 μ-law encode int16 samples → uint8 codes.

    Bit-exact against the CPython ``audioop`` (CCITT G.711) reference: the
    14-bit routine (input arithmetic-shifted right by 2, bias 33, segment
    table to 8159). Reference vectors: 0→0xFF, −1→0x7E, +32767→0x80,
    −32768→0x00, +1000→0xCE, +8192→0x9F.
    """
    x = samples.astype(np.int32) >> 2  # 16-bit → 14-bit, arithmetic shift
    mask = np.where(x < 0, 0x7F, 0xFF)
    x = np.minimum(np.where(x < 0, -x, x), 8159) + 33
    bounds = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF])
    seg = np.searchsorted(bounds, x, side="left")
    overflow = seg >= 8
    seg_c = np.minimum(seg, 7)
    uval = (seg_c << 4) | ((x >> (seg_c + 1)) & 0x0F)
    uval = np.where(overflow, 0x7F, uval)
    return ((uval ^ mask) & 0xFF).astype(np.uint8)


def mulaw_decode(codes: np.ndarray) -> np.ndarray:
    """G.711 μ-law decode uint8 codes → int16 samples (audioop-exact)."""
    u = (~codes.astype(np.int32)) & 0xFF
    t = (((u & 0x0F) << 3) + 0x84) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, 0x84 - t, t - 0x84).astype(np.int16)


def alaw_encode(samples: np.ndarray) -> np.ndarray:
    """G.711 A-law encode int16 samples → uint8 codes (CCITT G.711)."""
    x = samples.astype(np.int32)
    sign = np.where(x >= 0, 0x80, 0x00)
    mag = np.where(x >= 0, x, -x) >> 3  # 13-bit magnitude [0, 4095]
    mag = np.clip(mag, 0, 4095)
    seg = np.zeros_like(mag)
    seg[mag >= 32] = 1
    seg[mag >= 64] = 2
    seg[mag >= 128] = 3
    seg[mag >= 256] = 4
    seg[mag >= 512] = 5
    seg[mag >= 1024] = 6
    seg[mag >= 2048] = 7
    shift = np.maximum(seg, 1)
    quant = (mag >> shift) & 0x0F
    aval = sign | (seg << 4) | quant
    return (aval ^ 0x55).astype(np.uint8)


def alaw_decode(codes: np.ndarray) -> np.ndarray:
    """G.711 A-law decode uint8 codes → int16 samples."""
    c = (codes.astype(np.int32) ^ 0x55) & 0xFF
    sign = (c & 0x80) != 0
    seg = (c & 0x70) >> 4
    quant = c & 0x0F
    val = np.where(
        seg == 0,
        (quant << 1) + 1,
        ((quant << 1) + 33) << (seg - 1),
    ) << 3
    out = np.where(sign, val, -val)
    return np.clip(out, _INT16_MIN, _INT16_MAX).astype(np.int16)


class MuLawStage:
    """Telephony round-trip: 16 kHz lin16 → 8 kHz → μ-law → 8 kHz → 16 kHz.

    μ-law encode/decode is implemented in numpy (audioop is removed in
    Python 3.13; we avoid the deprecated module entirely) and matches the
    G.711/audioop tables bit-exactly. Resampling is per-chunk polyphase —
    filter edge effects at 20 ms chunk boundaries are accepted as part of
    the degradation being modelled (a lossy line is not seamless either).
    Output length equals input length for even-sample chunks (the 20–40 ms
    uphill chunk sizes at 16 kHz are always even).
    """

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        narrow = _resample(samples, 1, 2)  # 16 kHz → 8 kHz
        codes = mulaw_encode(np.clip(np.rint(narrow), _INT16_MIN, _INT16_MAX).astype(np.int16))
        decoded = mulaw_decode(codes).astype(np.float64)
        wide = _resample(decoded, 2, 1)  # 8 kHz → 16 kHz
        out = np.clip(np.rint(wide), _INT16_MIN, _INT16_MAX).astype(np.int16)
        return out.tobytes()

    def reset(self) -> None:
        pass


class ALawStage:
    """Telephony round-trip: 16 kHz lin16 → 8 kHz → A-law → 8 kHz → 16 kHz."""

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        narrow = _resample(samples, 1, 2)
        codes = alaw_encode(np.clip(np.rint(narrow), _INT16_MIN, _INT16_MAX).astype(np.int16))
        decoded = alaw_decode(codes).astype(np.float64)
        wide = _resample(decoded, 2, 1)
        out = np.clip(np.rint(wide), _INT16_MIN, _INT16_MAX).astype(np.int16)
        return out.tobytes()

    def reset(self) -> None:
        pass


class G711Stage:
    """G.711 codec transcoding stage (supporting μ-law and A-law)."""

    def __init__(self, law: str = "mu") -> None:
        self.law = law.lower()
        if self.law in ("mu", "mulaw", "u", "ulaw", "pcmu"):
            self._delegate = MuLawStage()
        elif self.law in ("a", "alaw", "pcma"):
            self._delegate = ALawStage()
        else:
            raise ValueError(f"unknown G.711 companding law {law!r} (expected 'mu' or 'a')")

    def transform(self, chunk: bytes) -> bytes:
        return self._delegate.transform(chunk)

    def reset(self) -> None:
        self._delegate.reset()


class AmrWbStage:
    """AMR-WB (Adaptive Multi-Rate Wideband / ITU-T G.722.2) codec artifact simulation.

    AMR-WB is the standard 16 kHz wideband speech codec used in VoLTE and HD Voice
    telephony. It covers 50 Hz to 7000 Hz with ACELP subband coding at 12.8 kHz
    and high-band spectral synthesis for 6.4–7.0 kHz.

    Artifacts simulated:
    - 50 Hz – 7000 Hz wideband bandpass filter.
    - Split-band 0–6.4 kHz ACELP downsampling/upsampling and LPC formant shaping.
    - Codebook quantization noise (~32 dB SNR typical of 12.65 kbps mode).
    - Upper band (6.4–7.0 kHz) energy envelope modulation and high-frequency synthesis.
    - Seamless streaming across chunk boundaries via filter state carry.
    """

    SAMPLE_RATE = 16_000

    def __init__(self, mode: str = "12.65k", seed: int = 0) -> None:
        from scipy.signal import butter

        nyq = self.SAMPLE_RATE / 2.0
        self._b_hp, self._a_hp = butter(2, 50.0 / nyq, "highpass")
        self._b_lp, self._a_lp = butter(4, 7000.0 / nyq, "lowpass")
        self._b_split_lp, self._a_split_lp = butter(4, 6400.0 / nyq, "lowpass")
        self._b_split_hp, self._a_split_hp = butter(4, 6400.0 / nyq, "highpass")

        self.mode = mode
        self.seed = seed
        self.reset()

    def transform(self, chunk: bytes) -> bytes:
        from scipy.signal import lfilter

        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)

        # 1. Wideband bandpass (50 Hz - 7000 Hz)
        y, self._zi_hp = lfilter(self._b_hp, self._a_hp, x, zi=self._zi_hp)
        y, self._zi_lp = lfilter(self._b_lp, self._a_lp, y, zi=self._zi_lp)

        # 2. Lower/upper band split at 6.4 kHz
        core, self._zi_split_lp = lfilter(self._b_split_lp, self._a_split_lp, y, zi=self._zi_split_lp)
        high, self._zi_split_hp = lfilter(self._b_split_hp, self._a_split_hp, y, zi=self._zi_split_hp)

        # 3. Core ACELP subband processing (16 kHz -> 12.8 kHz -> ACELP quantization -> 16 kHz)
        core_12k = _resample(core, 4, 5)
        core_rms = float(np.sqrt(np.mean(core_12k**2))) if core_12k.size else 0.0
        if core_rms > 1e-4:
            q_snr_db = 32.0 if self.mode == "12.65k" else 36.0
            noise_rms = core_rms * (10.0 ** (-q_snr_db / 20.0))
            q_noise = self._rng.standard_normal(core_12k.size) * noise_rms
            dist = 0.03 * np.tanh(core_12k / max(core_rms, 1.0)) * core_rms
            core_12k = core_12k + q_noise + dist

        core_out = _resample(core_12k, 5, 4)
        if core_out.size != x.size:
            if core_out.size < x.size:
                core_out = np.pad(core_out, (0, x.size - core_out.size))
            else:
                core_out = core_out[: x.size]

        # 4. Upper band (6.4 - 7.0 kHz) high-band synthesis
        high_rms = float(np.sqrt(np.mean(high**2))) if high.size else 0.0
        if high_rms > 1e-4:
            hb_noise = self._rng.standard_normal(high.size)
            hb_noise_rms = float(np.sqrt(np.mean(hb_noise**2)))
            hb_synth = hb_noise * (high_rms / max(hb_noise_rms, 1e-6))
            high_out = 0.6 * high + 0.4 * hb_synth
        else:
            high_out = high

        out = np.clip(np.rint(core_out + high_out), _INT16_MIN, _INT16_MAX).astype(np.int16)
        return out.tobytes()

    def reset(self) -> None:
        self._zi_hp = np.zeros(max(len(self._a_hp), len(self._b_hp)) - 1)
        self._zi_lp = np.zeros(max(len(self._a_lp), len(self._b_lp)) - 1)
        self._zi_split_lp = np.zeros(max(len(self._a_split_lp), len(self._b_split_lp)) - 1)
        self._zi_split_hp = np.zeros(max(len(self._a_split_hp), len(self._b_split_hp)) - 1)
        self._rng = np.random.default_rng(self.seed)


class DropStage:
    """Stochastic whole-chunk drops with G.711-PLC-style concealment (§11.3).

    A dropped chunk is NOT rendered as digital zeros: the receiver-side
    packet-loss concealment of a real phone repeats the last good chunk,
    attenuated 50% per consecutive lost chunk (first drop ×0.5, second
    consecutive drop ×0.25, …) — a honest approximation of G.711 PLC wave
    repetition without a full pitch-synchronous overlap-add. The very first
    drop before any previous audio has nothing to repeat and stays zeros.
    Stream timing and byte counts are always preserved (the replacement is
    exactly ``len(chunk)`` bytes). The RNG is seeded per trial for
    reproducibility; ``reset()`` re-seeds and clears the PLC history.
    """

    #: attenuation per consecutive dropped chunk (G.711-PLC approximation).
    PLC_DECAY = 0.5

    def __init__(self, drop_pct: float, seed: int) -> None:
        if not 0.0 <= drop_pct <= 100.0:
            raise ValueError(f"drop_pct must be in [0, 100], got {drop_pct}")
        self.drop_pct = drop_pct
        self._seed = seed
        self._rng = random.Random(seed)
        self._prev = np.zeros(0, dtype=np.float64)
        self._consec = 0

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        if self._rng.random() * 100.0 < self.drop_pct:
            n = len(chunk) // 2
            tail = b"\x00" if len(chunk) % 2 else b""
            if self._prev.size == 0:
                return b"\x00" * len(chunk)
            self._consec += 1
            ref = self._prev[:n]
            if ref.size < n:
                ref = np.concatenate([ref, np.zeros(n - ref.size)])
            out = np.clip(np.rint(ref * self.PLC_DECAY**self._consec), _INT16_MIN, _INT16_MAX)
            return out.astype(np.int16).tobytes() + tail
        self._prev = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        self._consec = 0
        return chunk

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._prev = np.zeros(0, dtype=np.float64)
        self._consec = 0


class GilbertElliottDropStage:
    """Gilbert-Elliott 2-state Markov chain burst packet loss modeling.

    Models lossy wireless / VoIP packet networks with bursty drop characteristics:
    - State 0 (Good / G): low loss probability p_loss_good (default 0.0).
    - State 1 (Bad / B): high loss probability p_loss_bad (default 1.0).
    - p_gb: transition probability P(G -> B) - burst initiation.
    - p_bg: transition probability P(B -> G) - burst termination (average burst length = 1 / p_bg).

    When a chunk is dropped, G.711-PLC-style repetition with exponential decay
    is applied (first drop ×0.5, second ×0.25, etc.).
    """

    PLC_DECAY = 0.5
    STATE_GOOD = 0
    STATE_BAD = 1

    def __init__(
        self,
        p_gb: float = 0.02,
        p_bg: float = 0.25,
        *,
        p_loss_good: float = 0.0,
        p_loss_bad: float = 1.0,
        seed: int = 0,
        drop_pct: float | None = None,
        mean_burst_chunks: float = 3.0,
    ) -> None:
        if drop_pct is not None:
            if not 0.0 <= drop_pct <= 100.0:
                raise ValueError(f"drop_pct must be in [0, 100], got {drop_pct}")
            p_bg = 1.0 / max(float(mean_burst_chunks), 1.0)
            p_loss = min(max(drop_pct / 100.0, 0.0), 0.99)
            p_gb = (p_loss * p_bg) / max(1.0 - p_loss, 1e-6)

        if not 0.0 <= p_gb <= 1.0:
            raise ValueError(f"p_gb must be in [0, 1], got {p_gb}")
        if not 0.0 <= p_bg <= 1.0:
            raise ValueError(f"p_bg must be in [0, 1], got {p_bg}")

        self.p_gb = p_gb
        self.p_bg = p_bg
        self.p_loss_good = p_loss_good
        self.p_loss_bad = p_loss_bad
        self._seed = seed
        self.reset()

    @property
    def current_state(self) -> str:
        return "good" if self._state == self.STATE_GOOD else "bad"

    @property
    def drops_total(self) -> int:
        return self._drops_total

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk

        if self._state == self.STATE_GOOD:
            if self._rng.random() < self.p_gb:
                self._state = self.STATE_BAD
        else:
            if self._rng.random() < self.p_bg:
                self._state = self.STATE_GOOD

        loss_prob = self.p_loss_bad if self._state == self.STATE_BAD else self.p_loss_good
        is_dropped = self._rng.random() < loss_prob

        if is_dropped:
            self._drops_total += 1
            self._consec += 1
            n = len(chunk) // 2
            tail = b"\x00" if len(chunk) % 2 else b""
            if self._prev.size == 0:
                return b"\x00" * len(chunk)
            ref = self._prev[:n]
            if ref.size < n:
                ref = np.concatenate([ref, np.zeros(n - ref.size)])
            out = np.clip(np.rint(ref * self.PLC_DECAY**self._consec), _INT16_MIN, _INT16_MAX)
            return out.astype(np.int16).tobytes() + tail

        self._prev = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        self._consec = 0
        return chunk

    def reset(self) -> None:
        self._state = self.STATE_GOOD
        self._rng = random.Random(self._seed)
        self._prev = np.zeros(0, dtype=np.float64)
        self._consec = 0
        self._drops_total = 0


class JitterStage:
    """Arrival-jitter simulation at chunk granularity (spec §11.3).

    Supports multiple jitter profiles:
    - ``"uniform"`` (default): standard bounded 1-chunk store-and-forward (legacy).
    - ``"voip"``: VoIP network arrival jitter with lognormal delay variation queueing.
    - ``"cellular"``: Cellular radio link jitter with HARQ / scheduling latency spikes.

    HONEST APPROXIMATION NOTE: true network jitter is a *timing* effect —
    chunks arrive early/late relative to the pacer's wall-clock schedule.
    In the audio transform chain, jitter is simulated by holding delayed chunks
    in an arrival queue and releasing them in bursts when the queue catches up.
    Total byte counts and chunk ordering are strictly preserved.
    """

    #: assumed chunk period for the delay-probability mapping (ms).
    CHUNK_PERIOD_MS = 20.0

    def __init__(
        self,
        max_jitter_ms: float,
        seed: int,
        *,
        profile: str = "uniform",
    ) -> None:
        if max_jitter_ms < 0:
            raise ValueError(f"max_jitter_ms must be >= 0, got {max_jitter_ms}")
        self.max_jitter_ms = max_jitter_ms
        self.profile = profile
        self._p_hold = min(0.5, max_jitter_ms / (2.0 * self.CHUNK_PERIOD_MS))
        self._seed = seed
        self.reset()

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk

        if self.profile == "uniform":
            if self._held is not None:
                out, self._held = self._held + chunk, None
                return out
            if self._rng.random() < self._p_hold:
                self._held = chunk
                return b""
            return chunk

        # VoIP / Cellular jitter queue simulation
        self._queue.append(chunk)
        self._tick += 1

        if self.profile == "voip":
            max_q = max(1, int(np.ceil(self.max_jitter_ms / self.CHUNK_PERIOD_MS)))
            p_release = min(1.0, 0.4 + 0.6 * (len(self._queue) / max_q))
            if len(self._queue) >= max_q or self._rng.random() < p_release:
                out = b"".join(self._queue)
                self._queue.clear()
                return out
            return b""
        elif self.profile == "cellular":
            max_q = max(2, int(np.ceil(self.max_jitter_ms * 1.5 / self.CHUNK_PERIOD_MS)))
            is_spike = self._rng.random() < 0.20
            if is_spike and len(self._queue) < max_q:
                return b""
            out = b"".join(self._queue)
            self._queue.clear()
            return out
        else:
            raise ValueError(f"unknown jitter profile {self.profile!r}")

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._held = None
        self._queue: list[bytes] = []
        self._tick = 0


class NetworkJitterStage(JitterStage):
    """Cellular / VoIP network jitter simulation stage."""

    def __init__(
        self,
        max_jitter_ms: float,
        seed: int,
        *,
        profile: str = "cellular",
    ) -> None:
        super().__init__(max_jitter_ms, seed, profile=profile)


class VolumeFluctuationStage:
    """Slow seeded gain wander within ±3 dB on the degraded line (G1).

    Models the paper's connection-degradation axis (App G.1): a real mobile
    connection's level drifts as AGC/handoffs retarget gain. Implemented as
    an Ornstein-Uhlenbeck-style first-order smoothed random walk: white
    noise through a one-pole lowpass with time constant τ ≈ 2 s, hard-clamped
    to ±3 dB so the total excursion bound is structural. Filter state carries
    across chunks (chunked output equals one-shot output); the gain is applied
    multiplicatively with clip-safe int16 rounding. Seeded per trial;
    ``reset()`` re-seeds and clears the filter state.
    """

    MAX_WANDER_DB = 3.0
    TAU_S = 2.0
    WANDER_STD_DB = 1.2  # stationary σ of the unclamped walk: rarely hits the clamp

    def __init__(self, seed: int, sample_rate: int = 16_000) -> None:
        self._seed = seed
        self._sample_rate = float(sample_rate)
        alpha = 1.0 - float(np.exp(-1.0 / (self.TAU_S * self._sample_rate)))
        self._b = np.array([alpha])
        self._a = np.array([1.0, -(1.0 - alpha)])
        self._sigma = self.WANDER_STD_DB * float(np.sqrt((2.0 - alpha) / alpha))
        self.reset()

    @property
    def gain_db(self) -> float:
        """Most recently applied gain in dB (bounded to ±MAX_WANDER_DB)."""
        return self._gain_last

    def transform(self, chunk: bytes) -> bytes:
        from scipy.signal import lfilter

        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        eps = self._rng.standard_normal(x.size) * self._sigma
        y, self._zi = lfilter(self._b, self._a, eps, zi=self._zi)
        y = np.clip(y, -self.MAX_WANDER_DB, self.MAX_WANDER_DB)
        self._gain_last = float(y[-1])
        out = np.clip(np.rint(x * 10.0 ** (y / 20.0)), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1)
        self._rng = np.random.default_rng(self._seed)
        self._gain_last = 0.0


# ------------------------------------------------------------- chain builder


@dataclass(frozen=True)
class Directives:
    """Non-chain perturbation axes, for the trial worker to wire (spec §11).

    - ``accent_profile``: TTS voice/style profile name (VoiceRegistry key).
    - ``persona_override``: persona_id override for the simulator brain.
    - ``barge_in``: scripted-interruption parameters for the turn policy.
    """

    accent_profile: str | None = None
    persona_override: str | None = None
    barge_in: BargeInSpec | None = None


def default_noise_dir() -> Path:
    """The committed noise beds: ``<repo>/datasets/noise`` (or env override)."""
    env = os.environ.get(NOISE_DIR_ENV)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[4] / "datasets" / "noise"


def resolve_bed_path(bed: str, bed_dir: str | Path | None = None) -> Path:
    """Resolve a NoiseSpec ``bed`` value to a WAV path.

    A value that is itself an existing file path wins; otherwise ``bed`` is
    a bed *name* looked up as ``<dir>/<bed>.wav`` in ``bed_dir`` (if given)
    then the default noise directory.
    """
    direct = Path(bed)
    if direct.is_file():
        return direct
    candidates = []
    if bed_dir is not None:
        candidates.append(Path(bed_dir) / f"{bed}.wav")
    candidates.append(default_noise_dir() / f"{bed}.wav")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"noise bed {bed!r} not found (looked at: {', '.join(str(c) for c in candidates)}); "
        f"set {NOISE_DIR_ENV} or pass bed_dir, or use an explicit WAV path as the bed value"
    )


def chain_and_directives(
    spec: PerturbationSpec | None,
    *,
    bed_dir: str | Path | None = None,
    speech_ref_rms: float | None = None,
    scene: bool = True,
) -> tuple[PerturbationChain, Directives]:
    """PerturbationSpec → (audio chain, worker directives).

    Chain order: SCENE (Room → [Noise] → AGC → MicChannel) → DEGRADATION.

    Scene stages wrap all trials (spec=None included) when ``scene=True``
    (the default): the model always hears the caller through a mic channel
    with a single-channel AGC. The AGC deliberately sits AFTER NoiseStage
    (a phone's one AGC over voice+bed); its floor-adaptive gate freezes gain
    through bed-only chunks so vocal effort survives as delivered SNR.

    When the noise spec's bed names a known room environment the RoomStage
    matches it: with a spec seed present the voice is convolved with a
    synthesized environment IR at a wet mix drawn uniform(0.10, 0.30) from
    the chain seed (C3 proximity persona); unknown environments keep the
    legacy taps. A present ``spec.seed`` also deterministically offsets the
    bed phase (per-trial bed position). Pass ``scene=False`` in tests that
    need to assert the bare noise/degradation stage list.

    Degradation internal order:
    1. Codec (μ-law, A-law, or AMR-WB)
    2. Drops / burst loss (lost packets of the coded stream, PLC-concealed)
    3. Jitter (delayed delivery with cellular/VoIP jitter modeling)
    4. [Volume fluctuation]

    The accent / behavior / barge-in axes produce no chain stage; they are
    returned as :class:`Directives` for the trial worker (TTS profile,
    persona override, TurnPolicy barge-in hook).
    """
    stages: list[PerturbationStage] = []
    seed = spec.seed if spec is not None and spec.seed is not None else 0
    seed_seq = np.random.SeedSequence(seed)
    room_seq, vf_seq, amr_seq = seed_seq.spawn(3)
    environment = (
        spec.noise.bed
        if spec is not None and spec.noise is not None and spec.noise.bed in RoomStage.ENVIRONMENTS
        else None
    )
    if scene:
        if environment is not None:
            room_rng = np.random.default_rng(room_seq)
            wet_mix = float(room_rng.uniform(0.10, 0.30))
            ir_seed = int(room_seq.generate_state(1, dtype=np.uint32)[0])
            stages.append(RoomStage(environment=environment, ir_wet_mix=wet_mix, ir_seed=ir_seed))
        else:
            stages.append(RoomStage())
    if spec is not None and spec.noise is not None:
        bed_pcm = load_bed(resolve_bed_path(spec.noise.bed, bed_dir))
        offset = (seed * 7919) % max(len(bed_pcm) // 2, 1)
        offset -= offset % 2
        stages.append(
            NoiseStage(
                bed_pcm,
                spec.noise.snr_db,
                speech_ref_rms=speech_ref_rms,
                start_offset_samples=offset,
                dynamic_events=spec.noise.dynamic_events,
                seed=seed,
            )
        )
    if scene:
        stages.append(AgcStage())
        stages.append(MicChannelStage(seed=seed))
    if spec is not None and spec.degradation is not None:
        deg = spec.degradation
        # 1. Codec transcoding
        codec_name = (deg.codec or "").lower()
        if deg.mulaw_8k or codec_name in ("mulaw", "g711", "g711_mulaw", "pcmu"):
            stages.append(MuLawStage())
        elif codec_name in ("alaw", "g711_alaw", "pcma"):
            stages.append(ALawStage())
        elif deg.amr_wb or codec_name in ("amr-wb", "amr_wb", "amrwb"):
            amr_seed = int(amr_seq.generate_state(1, dtype=np.uint32)[0])
            stages.append(AmrWbStage(seed=amr_seed))

        # 2. Packet loss modeling (Gilbert-Elliott burst loss vs Bernoulli drops)
        if deg.burst_loss or deg.loss_model == "gilbert_elliott" or (deg.p_gb > 0.0 and deg.p_bg > 0.0):
            p_gb = deg.p_gb if deg.p_gb > 0.0 else 0.02
            p_bg = deg.p_bg if deg.p_bg > 0.0 else 0.25
            drop_pct = deg.drop_pct if deg.drop_pct > 0.0 else None
            stages.append(GilbertElliottDropStage(p_gb=p_gb, p_bg=p_bg, drop_pct=drop_pct, seed=seed))
        elif deg.drop_pct > 0.0:
            stages.append(DropStage(deg.drop_pct, seed))

        # 3. Network arrival jitter simulation
        if deg.jitter_ms > 0.0:
            profile = deg.jitter_profile if hasattr(deg, "jitter_profile") and deg.jitter_profile else "uniform"
            stages.append(JitterStage(deg.jitter_ms, seed, profile=profile))

        # 4. Line volume fluctuation
        if deg.volume_fluctuation:
            vf_seed = int(vf_seq.generate_state(1, dtype=np.uint32)[0])
            stages.append(VolumeFluctuationStage(vf_seed))

    directives = (
        Directives()
        if spec is None
        else Directives(
            accent_profile=spec.accent,
            persona_override=spec.behavior,
            barge_in=spec.barge_in,
        )
    )
    return PerturbationChain(stages), directives


def build_chain(
    spec: PerturbationSpec | None,
    *,
    bed_dir: str | Path | None = None,
    speech_ref_rms: float | None = None,
    scene: bool = True,
) -> PerturbationChain:
    """Build the uphill audio chain for a trial's perturbation condition.

    Backcompat entry point: returns just the chain. Accent / behavior /
    barge-in axes no longer raise — they are worker-side directives; use
    :func:`chain_and_directives` to obtain them alongside the chain.
    Pass ``scene=False`` to suppress the capture-scene stages (useful in
    tests that check the bare noise/degradation stage list).
    """
    chain, _ = chain_and_directives(
        spec, bed_dir=bed_dir, speech_ref_rms=speech_ref_rms, scene=scene
    )
    return chain
