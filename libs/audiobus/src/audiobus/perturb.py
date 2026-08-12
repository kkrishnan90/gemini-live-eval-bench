"""Uphill perturbation chain (spec §11).

The chain sits between the chunker and the pacer's `send` callable: every
uphill chunk is folded through the ordered stages before it reaches the Live
session, so the user-channel recording reflects what the model actually heard.

Phase 11: the real acoustic stages live here.

Stage order (spec §11 diagram): TTS output → NOISE (acoustic environment)
→ DEGRADATION (the line: μ-law round-trip, chunk drops, jitter) → pacer.
Noise comes first because the environment exists before the channel.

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


class AgcStage:
    """Speech-referenced mic gain (the caller's phone AGC).

    Nudges utterance level toward −20 dBFS: at most ±0.5 dB per chunk,
    bounded to ±12 dB total, adapting ONLY on chunks whose input RMS clears
    a speech gate — the gain is frozen through silence so the scene's noise
    floor never pumps. Placed FIRST in the chain, this makes the NoiseStage
    fixed −20 dBFS SNR reference true by construction for every TTS voice.
    """

    TARGET_RMS = 32768.0 * 10.0 ** (-20.0 / 20.0)
    GATE_RMS = 32768.0 * 10.0 ** (-45.0 / 20.0)
    MAX_GAIN_DB = 12.0
    STEP_DB = 0.5

    def __init__(self) -> None:
        self._gain_db = 0.0

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        rms = float(np.sqrt(np.mean(x**2)))
        if rms > self.GATE_RMS:
            applied = rms * 10.0 ** (self._gain_db / 20.0)
            err_db = 20.0 * np.log10(self.TARGET_RMS / max(applied, 1e-9))
            step = float(np.clip(err_db, -self.STEP_DB, self.STEP_DB))
            self._gain_db = float(np.clip(self._gain_db + step, -self.MAX_GAIN_DB, self.MAX_GAIN_DB))
        out = np.clip(np.rint(x * 10.0 ** (self._gain_db / 20.0)), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._gain_db = 0.0


class RoomStage:
    """Sparse early reflections: the caller's voice exists in a small space.

    Three FIR taps (13/23/37 ms at −13/−18/−23 dB) with history carried
    across chunks — bit-identical to one-shot filtering, so chunking adds
    no seams. The noise bed is NOT run through this stage (it sits before
    NoiseStage in the chain): beds are real room recordings already.
    """

    TAPS_MS = (13.0, 23.0, 37.0)
    GAINS = (0.22, 0.13, 0.07)

    def __init__(self, sample_rate: int = 16_000) -> None:
        self._delays = [int(sample_rate * t / 1000.0) for t in self.TAPS_MS]
        self._max_delay = max(self._delays)
        self._hist = np.zeros(self._max_delay, dtype=np.float64)

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        buf = np.concatenate([self._hist, x])
        y = x.copy()
        for d, g in zip(self._delays, self.GAINS, strict=True):
            y += g * buf[len(buf) - len(x) - d : len(buf) - d]
        self._hist = buf[-self._max_delay :]
        out = np.clip(np.rint(y), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._hist = np.zeros(self._max_delay, dtype=np.float64)


class MicChannelStage:
    """One shared capture channel for voice + environment.

    2nd-order Butterworth high-pass (90 Hz) and low-pass (7 kHz) with filter
    state carried across chunks (no per-chunk edge artifacts), plus a faint
    seeded comfort floor (−60 dBFS gaussian) so 'silence' is room-quiet, not
    digital black. Placed AFTER NoiseStage: voice and bed leave the chain
    wearing the same microphone fingerprint — the glue that makes the bed
    read as the caller's environment instead of an overlaid track.
    """

    COMFORT_DBFS = -60.0

    def __init__(self, seed: int = 0, sample_rate: int = 16_000) -> None:
        from scipy.signal import butter

        self._b_hp, self._a_hp = butter(2, 90.0 / (sample_rate / 2.0), "highpass")
        self._b_lp, self._a_lp = butter(2, 7000.0 / (sample_rate / 2.0), "lowpass")
        self._seed = seed
        self._comfort = 32768.0 * 10.0 ** (self.COMFORT_DBFS / 20.0)
        self.reset()

    def transform(self, chunk: bytes) -> bytes:
        from scipy.signal import lfilter

        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        x = x + self._rng.standard_normal(x.size) * self._comfort
        y, self._zi_hp = lfilter(self._b_hp, self._a_hp, x, zi=self._zi_hp)
        y, self._zi_lp = lfilter(self._b_lp, self._a_lp, y, zi=self._zi_lp)
        out = np.clip(np.rint(y), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._zi_hp = np.zeros(max(len(self._a_hp), len(self._b_hp)) - 1)
        self._zi_lp = np.zeros(max(len(self._a_lp), len(self._b_lp)) - 1)
        self._rng = np.random.default_rng(self._seed)


# -------------------------------------------------------------- noise axis


def load_bed(path: str | Path) -> bytes:
    """Load a noise bed: 16-bit mono WAV → 16 kHz 16-bit LE mono PCM bytes.

    Beds recorded at another sample rate are resampled via the same
    polyphase path as uphill TTS audio (`uplink.resample_to_16k`).
    """
    # local import: uplink imports perturb (chain type), avoid the cycle.
    from audiobus.uplink import resample_to_16k

    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1:
            raise ValueError(f"noise bed {path} must be mono, got {w.getnchannels()} channels")
        if w.getsampwidth() != 2:
            raise ValueError(f"noise bed {path} must be 16-bit PCM, got width {w.getsampwidth()}")
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()
    return resample_to_16k(pcm, rate)


class NoiseStage:
    """Continuous looped noise bed mixed under the user channel (spec §11.2).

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
    start of the bed.
    """

    def __init__(
        self,
        bed_pcm_16k: bytes,
        snr_db: float,
        *,
        speech_ref_rms: float | None = None,
    ) -> None:
        bed = np.frombuffer(bed_pcm_16k, dtype=np.int16).astype(np.float64)
        if bed.size == 0:
            raise ValueError("noise bed is empty")
        bed_rms = float(np.sqrt(np.mean(bed**2)))
        if bed_rms == 0.0:
            raise ValueError("noise bed is pure silence (zero RMS)")
        self.snr_db = snr_db
        ref = SPEECH_REF_RMS_DEFAULT if speech_ref_rms is None else float(speech_ref_rms)
        # target bed RMS so that ref / bed_rms == snr_db
        self._bed = bed * (ref / (10.0 ** (snr_db / 20.0)) / bed_rms)
        self._pos = 0

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        idx = (self._pos + np.arange(samples.size)) % self._bed.size
        self._pos = int((self._pos + samples.size) % self._bed.size)
        mixed = np.clip(np.rint(samples + self._bed[idx]), _INT16_MIN, _INT16_MAX)
        return mixed.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._pos = 0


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


class DropStage:
    """Stochastic whole-chunk drops (spec §11.3, e.g. 0.5–2%).

    A dropped chunk is replaced with an equal-length silence chunk (the
    packet never arrived; the playout side of a real receiver would render
    silence), so stream timing and byte counts are preserved. The RNG is
    seeded per trial for reproducibility; ``reset()`` re-seeds.
    """

    def __init__(self, drop_pct: float, seed: int) -> None:
        if not 0.0 <= drop_pct <= 100.0:
            raise ValueError(f"drop_pct must be in [0, 100], got {drop_pct}")
        self.drop_pct = drop_pct
        self._seed = seed
        self._rng = random.Random(seed)

    def transform(self, chunk: bytes) -> bytes:
        if chunk and self._rng.random() * 100.0 < self.drop_pct:
            return b"\x00" * len(chunk)
        return chunk

    def reset(self) -> None:
        self._rng = random.Random(self._seed)


class JitterStage:
    """Arrival-jitter approximation at chunk granularity (spec §11.3).

    HONEST APPROXIMATION NOTE: true network jitter is a *timing* effect —
    chunks arrive early/late relative to the pacer's wall-clock schedule —
    and belongs at the pacer level, which this stage cannot reach (a chain
    stage only transforms bytes). A micro time-warp of the audio itself
    would be wrong (that's a different distortion). Instead this stage
    models jitter as a bounded one-chunk store-and-forward: with probability
    ``p`` a chunk is held back (an empty send this tick) and emitted
    prepended to the next chunk — a net timing shift at one chunk period
    (20 ms) granularity, which IS expressible as a chunk transform. ``p`` is
    chosen so the *mean* added delay approximates ``max_jitter_ms / 2``
    (uniform jitter in [0, max]): ``p = min(0.5, max_jitter_ms / 40)``.
    Chunk loss is modelled separately by :class:`DropStage`. A chunk still
    held at utterance end is emitted with the next chunk through the stage —
    in the worker pipeline that is the SilenceKeeper's next frame, so no
    audio is ever lost.
    """

    #: assumed chunk period for the delay-probability mapping (ms).
    CHUNK_PERIOD_MS = 20.0

    def __init__(self, max_jitter_ms: float, seed: int) -> None:
        if max_jitter_ms < 0:
            raise ValueError(f"max_jitter_ms must be >= 0, got {max_jitter_ms}")
        self.max_jitter_ms = max_jitter_ms
        self._p_hold = min(0.5, max_jitter_ms / (2.0 * self.CHUNK_PERIOD_MS))
        self._seed = seed
        self._rng = random.Random(seed)
        self._held: bytes | None = None

    def transform(self, chunk: bytes) -> bytes:
        if self._held is not None:
            out, self._held = self._held + chunk, None
            return out
        if chunk and self._rng.random() < self._p_hold:
            self._held = chunk
            return b""
        return chunk

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._held = None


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
    # perturb.py → audiobus → src → libs/audiobus → libs → <repo>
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

    Chain order: SCENE (AGC → Room) → NOISE → MIC_CHANNEL → DEGRADATION.

    Scene stages wrap all trials (spec=None included) when ``scene=True``
    (the default): the model always hears the caller through a mic channel
    with AGC and early reflections. Pass ``scene=False`` in tests that need
    to assert the bare noise/degradation stage list.

    Degradation internal order: μ-law (the codec) → drops (lost packets of
    the *coded* stream) → jitter (delayed delivery of whatever survived).

    The accent / behavior / barge-in axes produce no chain stage; they are
    returned as :class:`Directives` for the trial worker (TTS profile,
    persona override, TurnPolicy barge-in hook).
    """
    stages: list[PerturbationStage] = []
    seed = spec.seed if spec is not None and spec.seed is not None else 0
    if scene:
        stages.append(AgcStage())
        stages.append(RoomStage())
    if spec is not None and spec.noise is not None:
        bed_pcm = load_bed(resolve_bed_path(spec.noise.bed, bed_dir))
        stages.append(NoiseStage(bed_pcm, spec.noise.snr_db, speech_ref_rms=speech_ref_rms))
    if scene:
        stages.append(MicChannelStage(seed=seed))
    if spec is not None and spec.degradation is not None:
        deg = spec.degradation
        if deg.mulaw_8k:
            stages.append(MuLawStage())
        if deg.drop_pct > 0.0:
            stages.append(DropStage(deg.drop_pct, seed))
        if deg.jitter_ms > 0.0:
            stages.append(JitterStage(deg.jitter_ms, seed))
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
