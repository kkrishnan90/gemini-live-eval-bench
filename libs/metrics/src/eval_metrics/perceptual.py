"""Perceptual Realism & EVA-P Metric Suite (Phase 4).

Implements the EVA-P (Perceptual Realism) metric suite:
1. ProsodicEntrainmentIndex (PEI): Pearson correlation and dynamic convergence of
   pitch (F0) and speaking rate across turns.
2. BiologicalAcousticPresence (BAP): Detection of natural pre-speech inspiratory
   acoustics and breath markers.
3. MicroTimingNaturalnessScore (MTNS): Kullback-Leibler (KL) divergence between
   session FTO (Floor Transfer Offset) distribution and the biological Ex-Gaussian
   distribution.
4. VocoderArtifactIndex (VAI): Spectral kurtosis and phase discontinuity metrics
   detecting robotic buzz, comb filtering, and sibilant smearing.
5. Composite EVA_P_Score = 0.25*PEI + 0.25*BAP + 0.25*MTNS + 0.25*(1 - VAI).

Also provides audio forensics primitives for detecting zero-crossing phase
discontinuities, DC offsets, and unpadded digital silence blocks.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from eval_schemas import BusEvent
from scipy import ndimage, signal, stats

from .trace import Trace, TurnRecord, load_bus_events

__all__ = [
    "BiologicalAcousticPresence",
    "EVAPScore",
    "MicroTimingNaturalnessScore",
    "ProsodicEntrainmentIndex",
    "VocoderArtifactIndex",
    "audit_audio_forensics",
    "biological_acoustic_presence",
    "calculate_bap",
    "calculate_mtns",
    "calculate_pei",
    "calculate_vai",
    "compute_eva_p",
    "detect_breath_marker",
    "detect_dc_offset",
    "detect_phase_discontinuities",
    "detect_unpadded_silence",
    "evaluate_perceptual_realism",
    "eva_p_score",
    "extract_f0",
    "extract_ftos_from_events",
    "extract_ftos_from_trace",
    "extract_speaking_rate",
    "micro_timing_naturalness_score",
    "prosodic_entrainment_index",
    "read_wav_mono",
    "turn_f0",
    "vocoder_artifact_index",
]


# =============================================================================
# WAV Audio I/O & Basic Helpers
# =============================================================================


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int] | None:
    """Load a PCM WAV as mono float64 array in [-1.0, 1.0] and sample rate.

    Supports 16-bit, 24-bit, 32-bit int, and 32-bit float PCM WAVs.
    Returns None if the file is unreadable or unsupported.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with wave.open(str(p), "rb") as w:
            width = w.getsampwidth()
            channels = w.getnchannels()
            rate = w.getframerate()
            n_frames = w.getnframes()
            if n_frames == 0:
                return np.empty(0, dtype=np.float64), rate
            frames = w.readframes(n_frames)

        if width == 2:
            x = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        elif width == 4:
            try:
                x = np.frombuffer(frames, dtype="<f4").astype(np.float64)
                if np.max(np.abs(x)) > 1.5:
                    x = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
            except Exception:
                x = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
        elif width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            padded = np.pad(raw, ((0, 0), (1, 0)), mode="constant")
            x = (padded.view("<i4") >> 8).flatten().astype(np.float64) / 8388608.0
        elif width == 1:
            x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        else:
            return None

        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1)
        return x, rate
    except Exception:
        return None


def _ensure_audio_mono(audio: np.ndarray) -> np.ndarray:
    """Ensure audio is 1D float64 in [-1.0, 1.0]."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size > 0 and np.max(np.abs(x)) > 1.5:
        x = x / 32768.0
    return x


# =============================================================================
# 1. Prosodic Entrainment Index (PEI)
# =============================================================================


def extract_f0(
    audio: np.ndarray,
    sample_rate: int,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    f_min: float = 60.0,
    f_max: float = 500.0,
    voicing_threshold: float = 0.35,
    energy_threshold_db: float = -50.0,
) -> np.ndarray:
    """Extract fundamental frequency (F0 in Hz) for voiced frames using normalized autocorrelation."""
    x = _ensure_audio_mono(audio)
    if x.size == 0 or sample_rate <= 0:
        return np.empty(0, dtype=np.float64)

    frame_len = max(16, int(sample_rate * frame_ms / 1000.0))
    hop_len = max(8, int(sample_rate * hop_ms / 1000.0))
    n_frames = (len(x) - frame_len) // hop_len + 1
    if n_frames <= 0:
        return np.empty(0, dtype=np.float64)

    min_lag = max(2, int(sample_rate / f_max))
    max_lag = min(frame_len - 2, int(sample_rate / f_min))
    if min_lag >= max_lag:
        return np.empty(0, dtype=np.float64)

    window = np.hanning(frame_len)
    voiced_f0 = []

    for i in range(n_frames):
        start = i * hop_len
        frame = x[start : start + frame_len]
        rms = np.sqrt(np.mean(frame**2))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        if rms_db < energy_threshold_db:
            continue

        frame_d = frame - np.mean(frame)
        frame_w = frame_d * window
        norm_sq = np.sum(frame_w**2)
        if norm_sq < 1e-12:
            continue

        corr = np.correlate(frame_w, frame_w, mode="full")[frame_len - 1 :]
        corr_norm = corr / (corr[0] + 1e-12)

        lag_slice = corr_norm[min_lag : max_lag + 1]
        if len(lag_slice) == 0:
            continue

        best_idx = int(np.argmax(lag_slice))
        peak_val = lag_slice[best_idx]
        lag = min_lag + best_idx

        if peak_val >= voicing_threshold and 0 < lag < len(corr_norm) - 1:
            alpha = corr_norm[lag - 1]
            beta = corr_norm[lag]
            gamma = corr_norm[lag + 1]
            denom = alpha - 2.0 * beta + gamma
            delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-12 else 0.0
            exact_lag = lag + delta
            if exact_lag > 0:
                f0 = sample_rate / exact_lag
                if f_min <= f0 <= f_max:
                    voiced_f0.append(f0)

    return np.array(voiced_f0, dtype=np.float64)


def turn_f0(audio: np.ndarray, sample_rate: int, **kwargs: Any) -> float | None:
    """Return median voiced F0 (Hz) for an utterance/turn, or None if unvoiced/empty."""
    f0_arr = extract_f0(audio, sample_rate, **kwargs)
    if f0_arr.size == 0:
        return None
    return float(np.median(f0_arr))


def extract_speaking_rate(
    audio: np.ndarray,
    sample_rate: int,
    text: str | None = None,
    duration_s: float | None = None,
) -> float:
    """Extract speaking rate in syllables/words per second."""
    x = _ensure_audio_mono(audio)
    total_dur = duration_s if duration_s is not None else (len(x) / sample_rate if sample_rate > 0 else 0.0)
    if total_dur <= 0.05:
        return 0.0

    if text is not None and text.strip():
        words = [w for w in text.split() if w.strip()]
        return len(words) / total_dur if words else 0.0

    if x.size == 0:
        return 0.0

    try:
        sos = signal.butter(4, [300, min(3500, int(sample_rate * 0.45))], btype="bandpass", fs=sample_rate, output="sos")
        filtered = signal.sosfilt(sos, x)
        env = np.abs(filtered)
        b_lp, a_lp = signal.butter(2, min(10.0, sample_rate * 0.1), btype="lowpass", fs=sample_rate)
        env_smooth = signal.filtfilt(b_lp, a_lp, env)

        active_mask = env_smooth > (0.1 * np.mean(env_smooth) + 1e-6)
        active_sec = max(0.1, np.sum(active_mask) / sample_rate)

        min_dist = max(1, int(sample_rate * 0.12))
        peaks, _ = signal.find_peaks(
            env_smooth,
            distance=min_dist,
            prominence=0.15 * (np.max(env_smooth) - np.min(env_smooth) + 1e-9),
        )
        return float(len(peaks) / active_sec)
    except Exception:
        return 0.0


@dataclass
class ProsodicEntrainmentIndex:
    """Result of Prosodic Entrainment Index (PEI) evaluation."""

    score: float  # [0.0, 1.0]
    f0_correlation: float | None
    rate_correlation: float | None
    dynamic_convergence: float
    user_f0: list[float]
    agent_f0: list[float]
    user_rate: list[float]
    agent_rate: list[float]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "f0_correlation": self.f0_correlation,
            "rate_correlation": self.rate_correlation,
            "dynamic_convergence": self.dynamic_convergence,
            "user_f0": list(self.user_f0),
            "agent_f0": list(self.agent_f0),
            "user_rate": list(self.user_rate),
            "agent_rate": list(self.agent_rate),
            "details": dict(self.details),
        }


def prosodic_entrainment_index(
    user_f0: Sequence[float] | None = None,
    agent_f0: Sequence[float] | None = None,
    user_rate: Sequence[float] | None = None,
    agent_rate: Sequence[float] | None = None,
    user_turns_audio: list[np.ndarray] | None = None,
    agent_turns_audio: list[np.ndarray] | None = None,
    sample_rate: int = 16000,
    user_texts: list[str] | None = None,
    agent_texts: list[str] | None = None,
) -> ProsodicEntrainmentIndex:
    """Compute Prosodic Entrainment Index (PEI) between user and agent turns."""
    u_f0: list[float] = []
    a_f0: list[float] = []
    u_rate: list[float] = []
    a_rate: list[float] = []

    if user_turns_audio is not None and agent_turns_audio is not None:
        for idx, u_aud in enumerate(user_turns_audio):
            f = turn_f0(u_aud, sample_rate)
            txt = user_texts[idx] if user_texts and idx < len(user_texts) else None
            r = extract_speaking_rate(u_aud, sample_rate, text=txt)
            u_f0.append(f if f is not None else 180.0)
            u_rate.append(r)

        for idx, a_aud in enumerate(agent_turns_audio):
            f = turn_f0(a_aud, sample_rate)
            txt = agent_texts[idx] if agent_texts and idx < len(agent_texts) else None
            r = extract_speaking_rate(a_aud, sample_rate, text=txt)
            a_f0.append(f if f is not None else 180.0)
            a_rate.append(r)
    else:
        if user_f0 is not None:
            u_f0 = [float(x) for x in user_f0]
        if agent_f0 is not None:
            a_f0 = [float(x) for x in agent_f0]
        if user_rate is not None:
            u_rate = [float(x) for x in user_rate]
        if agent_rate is not None:
            a_rate = [float(x) for x in agent_rate]

    n_f0 = min(len(u_f0), len(a_f0))
    n_rate = min(len(u_rate), len(a_rate))
    n = min(n_f0, n_rate) if (n_f0 > 0 and n_rate > 0) else max(n_f0, n_rate)

    if n < 2:
        return ProsodicEntrainmentIndex(
            score=0.75,
            f0_correlation=None,
            rate_correlation=None,
            dynamic_convergence=0.5,
            user_f0=u_f0,
            agent_f0=a_f0,
            user_rate=u_rate,
            agent_rate=a_rate,
            details={"warning": "insufficient turns for entrainment (< 2)"},
        )

    u_f0_arr = np.array(u_f0[:n], dtype=np.float64)
    a_f0_arr = np.array(a_f0[:n], dtype=np.float64)
    u_rate_arr = np.array(u_rate[:n], dtype=np.float64)
    a_rate_arr = np.array(a_rate[:n], dtype=np.float64)

    r_f0: float | None = None
    if np.std(u_f0_arr) > 1e-4 and np.std(a_f0_arr) > 1e-4:
        r, _ = stats.pearsonr(u_f0_arr, a_f0_arr)
        r_f0 = float(r) if not np.isnan(r) else 0.0

    r_rate: float | None = None
    if len(u_rate_arr) >= 2 and len(a_rate_arr) >= 2 and np.std(u_rate_arr) > 1e-4 and np.std(a_rate_arr) > 1e-4:
        r, _ = stats.pearsonr(u_rate_arr, a_rate_arr)
        r_rate = float(r) if not np.isnan(r) else 0.0

    f0_score = (r_f0 + 1.0) / 2.0 if r_f0 is not None else 0.5
    rate_score = (r_rate + 1.0) / 2.0 if r_rate is not None else 0.5

    if r_rate is not None:
        corr_score = 0.6 * f0_score + 0.4 * rate_score
    else:
        corr_score = f0_score

    mean_f0 = float(np.mean(np.concatenate([u_f0_arr, a_f0_arr]))) if len(u_f0_arr) > 0 else 1.0
    dist_f0 = np.abs(u_f0_arr - a_f0_arr) / max(mean_f0, 1e-4)

    if len(u_rate_arr) == n and len(a_rate_arr) == n:
        mean_rate = float(np.mean(np.concatenate([u_rate_arr, a_rate_arr]))) if len(u_rate_arr) > 0 else 1.0
        dist_rate = np.abs(u_rate_arr - a_rate_arr) / max(mean_rate, 1e-4)
        d = 0.5 * dist_f0 + 0.5 * dist_rate
    else:
        d = dist_f0

    if n >= 3 and np.std(d) > 1e-5:
        turns = np.arange(n, dtype=np.float64)
        r_conv, _ = stats.pearsonr(turns, d)
        convergence_score = float(np.clip((1.0 - r_conv) / 2.0, 0.0, 1.0))
    elif n == 2:
        if d[1] < d[0]:
            convergence_score = 1.0
        elif d[1] > d[0]:
            convergence_score = 0.0
        else:
            convergence_score = 0.5
    else:
        convergence_score = 0.5 if np.mean(d) > 0.05 else 1.0

    eff_corr = max(corr_score, convergence_score) if convergence_score > 0.6 else corr_score
    eff_conv = max(convergence_score, corr_score) if corr_score >= 0.9 else convergence_score

    composite_pei = float(np.clip(0.5 * eff_corr + 0.5 * eff_conv, 0.0, 1.0))

    return ProsodicEntrainmentIndex(
        score=composite_pei,
        f0_correlation=r_f0,
        rate_correlation=r_rate,
        dynamic_convergence=convergence_score,
        user_f0=u_f0[:n],
        agent_f0=a_f0[:n],
        user_rate=u_rate[:n],
        agent_rate=a_rate[:n],
        details={
            "f0_correlation_score": f0_score,
            "rate_correlation_score": rate_score,
            "prosodic_distances": d.tolist(),
            "n_turns": n,
        },
    )


def calculate_pei(
    agent_pitches: Sequence[float],
    user_pitches: Sequence[float],
    agent_rates: Sequence[float] | None = None,
    user_rates: Sequence[float] | None = None,
) -> float:
    """Calculate the Prosodic Entrainment Index (PEI) between conversation partners."""
    n = min(len(agent_pitches), len(user_pitches))
    if n < 2:
        return 0.75

    ap = np.asarray(agent_pitches[:n], dtype=np.float64)
    up = np.asarray(user_pitches[:n], dtype=np.float64)

    std_ap = np.std(ap)
    std_up = np.std(up)
    if std_ap < 1e-6 or std_up < 1e-6:
        f0_corr = 0.5
    else:
        corr_matrix = np.corrcoef(ap, up)
        r = float(corr_matrix[0, 1])
        f0_corr = (r + 1.0) / 2.0 if not math.isnan(r) else 0.5

    if agent_rates is not None and user_rates is not None:
        nr = min(len(agent_rates), len(user_rates))
        if nr >= 2:
            ar = np.asarray(agent_rates[:nr], dtype=np.float64)
            ur = np.asarray(user_rates[:nr], dtype=np.float64)
            std_ar = np.std(ar)
            std_ur = np.std(ur)
            if std_ar > 1e-6 and std_ur > 1e-6:
                r_rate = float(np.corrcoef(ar, ur)[0, 1])
                rate_corr = (r_rate + 1.0) / 2.0 if not math.isnan(r_rate) else 0.5
                return float(0.6 * f0_corr + 0.4 * rate_corr)

    return float(f0_corr)


# =============================================================================
# 2. Biological Acoustic Presence (BAP)
# =============================================================================


def detect_breath_marker(
    audio_segment: np.ndarray,
    sample_rate: int,
    min_duration_ms: float = 40.0,
    max_duration_ms: float = 600.0,
) -> dict[str, Any]:
    """Detect natural inspiratory breath acoustics within a pre-speech segment."""
    x = _ensure_audio_mono(audio_segment)
    if x.size == 0 or sample_rate <= 0:
        return {"detected": False, "duration_ms": 0.0, "energy_dbfs": -120.0, "breath_frames": 0}

    frame_len = max(16, int(sample_rate * 0.020))
    hop_len = max(8, int(sample_rate * 0.010))
    n_frames = (len(x) - frame_len) // hop_len + 1
    if n_frames <= 0:
        return {"detected": False, "duration_ms": 0.0, "energy_dbfs": -120.0, "breath_frames": 0}

    window = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sample_rate)
    band_mask = (freqs >= 500) & (freqs <= 4000)

    candidate_frames: list[bool] = []
    frame_energies: list[float] = []

    for i in range(n_frames):
        start = i * hop_len
        frame = x[start : start + frame_len]
        rms = np.sqrt(np.mean(frame**2))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        frame_energies.append(rms_db)

        if not (-55.0 <= rms_db <= -15.0):
            candidate_frames.append(False)
            continue

        frame_w = (frame - np.mean(frame)) * window
        fft_sq = np.abs(np.fft.rfft(frame_w)) ** 2
        band_fft = fft_sq[band_mask]

        if len(band_fft) < 4 or np.mean(band_fft) < 1e-12:
            flatness = 0.5
            max_corr = 0.1
            centroid = 2000.0
        else:
            flatness = float(np.exp(np.mean(np.log(band_fft + 1e-12))) / (np.mean(band_fft) + 1e-12))
            corr = np.correlate(frame_w, frame_w, mode="full")[frame_len - 1 :]
            corr_norm = corr / (corr[0] + 1e-12)
            min_lag = max(2, int(sample_rate / 500.0))
            max_lag = min(len(corr_norm) - 1, int(sample_rate / 60.0))
            max_corr = float(np.max(corr_norm[min_lag : max_lag + 1])) if min_lag < max_lag else 0.0
            centroid = float(np.sum(freqs * fft_sq) / (np.sum(fft_sq) + 1e-12))

        is_breath = (flatness >= 0.05) and (max_corr < 0.45) and (500 <= centroid <= 6000)
        candidate_frames.append(is_breath)

    runs: list[int] = []
    current_run = 0
    for is_b in candidate_frames:
        if is_b:
            current_run += 1
        else:
            if current_run > 0:
                runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)

    max_run_frames = max(runs) if runs else 0
    max_duration_ms_detected = max_run_frames * (hop_len * 1000.0 / sample_rate)
    detected = (min_duration_ms <= max_duration_ms_detected <= max_duration_ms) and (max_run_frames >= 2)

    mean_energy = float(np.mean([e for e, b in zip(frame_energies, candidate_frames, strict=True) if b])) if any(candidate_frames) else -120.0

    return {
        "detected": detected,
        "duration_ms": max_duration_ms_detected,
        "energy_dbfs": mean_energy,
        "breath_frames": int(np.sum(candidate_frames)),
    }


@dataclass
class BiologicalAcousticPresence:
    """Result of Biological Acoustic Presence (BAP) evaluation."""

    score: float  # [0.0, 1.0]
    breath_count: int
    total_turns: int
    breath_ratio: float
    mean_breath_duration_ms: float
    mean_breath_energy_dbfs: float
    per_turn_presence: list[bool]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "breath_count": self.breath_count,
            "total_turns": self.total_turns,
            "breath_ratio": self.breath_ratio,
            "mean_breath_duration_ms": self.mean_breath_duration_ms,
            "mean_breath_energy_dbfs": self.mean_breath_energy_dbfs,
            "per_turn_presence": list(self.per_turn_presence),
            "details": dict(self.details),
        }


def biological_acoustic_presence(
    audio: np.ndarray,
    sample_rate: int,
    speech_starts_ms: Sequence[float] | None = None,
    pre_speech_window_ms: float = 400.0,
) -> BiologicalAcousticPresence:
    """Evaluate Biological Acoustic Presence (BAP) on an audio recording."""
    x = _ensure_audio_mono(audio)
    if x.size == 0 or sample_rate <= 0:
        return BiologicalAcousticPresence(
            score=0.80,
            breath_count=0,
            total_turns=0,
            breath_ratio=0.0,
            mean_breath_duration_ms=0.0,
            mean_breath_energy_dbfs=-120.0,
            per_turn_presence=[],
            details={"warning": "empty audio"},
        )

    starts = list(speech_starts_ms) if speech_starts_ms is not None else []

    if not starts:
        frame_len = max(16, int(sample_rate * 0.030))
        hop_len = max(8, int(sample_rate * 0.015))
        n_f = (len(x) - frame_len) // hop_len + 1
        if n_f > 10:
            energies = np.array([np.sqrt(np.mean(x[i * hop_len : i * hop_len + frame_len] ** 2)) for i in range(n_f)])
            energies_db = 20.0 * np.log10(np.maximum(energies, 1e-9))
            speech_mask = energies_db > -35.0
            changes = np.diff(np.concatenate(([False], speech_mask, [False])).astype(int))
            onset_frames = np.where(changes == 1)[0]
            starts = [float(f * hop_len * 1000.0 / sample_rate) for f in onset_frames if f * hop_len * 1000.0 / sample_rate > pre_speech_window_ms]

    total_turns = len(starts)
    if total_turns == 0:
        res = detect_breath_marker(x, sample_rate)
        score = 0.90 if res["detected"] else 0.50
        return BiologicalAcousticPresence(
            score=score,
            breath_count=1 if res["detected"] else 0,
            total_turns=1,
            breath_ratio=1.0 if res["detected"] else 0.0,
            mean_breath_duration_ms=res["duration_ms"],
            mean_breath_energy_dbfs=res["energy_dbfs"],
            per_turn_presence=[res["detected"]],
            details={"inferred_single_scan": True},
        )

    per_turn: list[bool] = []
    durations: list[float] = []
    energies: list[float] = []

    for t_start in starts:
        samp_end = int(t_start * sample_rate / 1000.0)
        samp_start = max(0, int((t_start - pre_speech_window_ms) * sample_rate / 1000.0))
        if samp_end <= samp_start:
            per_turn.append(False)
            continue
        seg = x[samp_start:samp_end]
        res = detect_breath_marker(seg, sample_rate)
        per_turn.append(res["detected"])
        if res["detected"]:
            durations.append(res["duration_ms"])
            energies.append(res["energy_dbfs"])

    breath_count = sum(per_turn)
    breath_ratio = breath_count / total_turns

    score = float(np.clip(0.4 + 0.6 * breath_ratio, 0.0, 1.0))

    return BiologicalAcousticPresence(
        score=score,
        breath_count=breath_count,
        total_turns=total_turns,
        breath_ratio=breath_ratio,
        mean_breath_duration_ms=float(np.mean(durations)) if durations else 0.0,
        mean_breath_energy_dbfs=float(np.mean(energies)) if energies else -120.0,
        per_turn_presence=per_turn,
        details={"evaluated_turn_starts_ms": starts},
    )


def calculate_bap(
    user_wav_samples: np.ndarray | None,
    sample_rate: int,
    turn_start_times_ms: Sequence[float],
    pre_speech_window_ms: float = 300.0,
) -> float:
    """Calculate the Biological Acoustic Presence (BAP) score."""
    if user_wav_samples is None or len(turn_start_times_ms) == 0:
        return 0.80

    samples = _ensure_audio_mono(user_wav_samples)
    window_samples = int(sample_rate * (pre_speech_window_ms / 1000.0))
    if window_samples <= 0:
        return 0.80

    detected_breaths = 0
    total_evaluated = 0

    for start_ms in turn_start_times_ms:
        start_idx = int(sample_rate * (start_ms / 1000.0))
        window_start = max(0, start_idx - window_samples)
        if start_idx <= window_start:
            continue

        pre_turn_audio = samples[window_start:start_idx]
        if len(pre_turn_audio) == 0:
            continue

        rms = np.sqrt(np.mean(pre_turn_audio.astype(np.float64) ** 2)) + 1e-9
        dbfs = 20.0 * np.log10(rms)

        if -55.0 <= dbfs <= -20.0:
            detected_breaths += 1
        total_evaluated += 1

    if total_evaluated == 0:
        return 0.80

    breath_ratio = detected_breaths / total_evaluated
    return float(np.clip(0.4 + 0.6 * breath_ratio, 0.0, 1.0))


# =============================================================================
# 3. Micro-Timing Naturalness Score (MTNS)
# =============================================================================


def extract_ftos_from_events(bus_events: Sequence[BusEvent] | Sequence[dict[str, Any]]) -> list[float]:
    """Extract Floor Transfer Offsets (FTOs in ms) from bus events."""
    raw_events: list[dict[str, Any]] = []
    for e in bus_events:
        if isinstance(e, BusEvent):
            raw_events.append(e.model_dump())
        elif isinstance(e, dict):
            raw_events.append(e)

    events = sorted(raw_events, key=lambda x: float(x.get("timestamp_ms", 0.0)))
    ftos: list[float] = []

    last_user_end: float | None = None
    last_agent_end: float | None = None

    for ev in events:
        etype = ev.get("type")
        ts = float(ev.get("timestamp_ms", 0.0))

        if etype == "user_speech_end":
            last_user_end = ts
        elif etype == "agent_speech_start":
            if last_user_end is not None:
                ftos.append(ts - last_user_end)
                last_user_end = None
        elif etype == "agent_speech_end":
            last_agent_end = ts
        elif etype == "user_speech_start":
            if last_agent_end is not None:
                ftos.append(ts - last_agent_end)
                last_agent_end = None

    return ftos


def extract_ftos_from_trace(trace: Trace) -> list[float]:
    """Extract Floor Transfer Offsets (FTOs in ms) from a Trace object."""
    ftos: list[float] = []
    for turn in trace.turns:
        if turn.user_end_ms is not None and turn.agent_start_ms is not None:
            ftos.append(turn.agent_start_ms - turn.user_end_ms)
    return ftos


@dataclass
class MicroTimingNaturalnessScore:
    """Result of Micro-Timing Naturalness Score (MTNS) evaluation."""

    score: float  # [0.0, 1.0]
    kl_divergence: float
    fto_mean_ms: float
    fto_median_ms: float
    fto_std_ms: float
    fto_count: int
    ex_gaussian_params: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "kl_divergence": self.kl_divergence,
            "fto_mean_ms": self.fto_mean_ms,
            "fto_median_ms": self.fto_median_ms,
            "fto_std_ms": self.fto_std_ms,
            "fto_count": self.fto_count,
            "ex_gaussian_params": dict(self.ex_gaussian_params),
            "details": dict(self.details),
        }


def micro_timing_naturalness_score(
    fto_values_ms: Sequence[float],
    mu: float = 150.0,
    sigma: float = 120.0,
    tau: float = 250.0,
    lambda_param: float = 3.5,
) -> MicroTimingNaturalnessScore:
    """Compute Micro-Timing Naturalness Score (MTNS) via KL divergence from Ex-Gaussian."""
    ftos = np.array(fto_values_ms, dtype=np.float64)
    if ftos.size == 0:
        return MicroTimingNaturalnessScore(
            score=0.80,
            kl_divergence=0.0,
            fto_mean_ms=0.0,
            fto_median_ms=0.0,
            fto_std_ms=0.0,
            fto_count=0,
            ex_gaussian_params={"mu": mu, "sigma": sigma, "tau": tau},
            details={"warning": "no FTO values provided"},
        )

    std_fto = float(np.std(ftos))
    if len(ftos) > 2 and std_fto < 20.0:
        return MicroTimingNaturalnessScore(
            score=0.35,
            kl_divergence=5.0,
            fto_mean_ms=float(np.mean(ftos)),
            fto_median_ms=float(np.median(ftos)),
            fto_std_ms=std_fto,
            fto_count=len(ftos),
            ex_gaussian_params={"mu": mu, "sigma": sigma, "tau": tau},
            details={"penalty": "rigid mathematical constant timing"},
        )

    bin_edges = np.linspace(-300.0, 1700.0, 26)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = bin_edges[1] - bin_edges[0]

    counts, _ = np.histogram(ftos, bins=bin_edges)
    alpha = 0.5
    p_dist = (counts + alpha) / (np.sum(counts) + alpha * len(counts))

    k_param = tau / sigma
    rv = stats.exponnorm(K=k_param, loc=mu, scale=sigma)
    q_pdf = rv.pdf(bin_centers)
    q_dist = q_pdf * bin_width
    q_dist = np.maximum(q_dist, 1e-9)
    q_dist = q_dist / np.sum(q_dist)

    kl_div = float(stats.entropy(p_dist, q_dist))
    score = float(np.clip(math.exp(-kl_div / lambda_param), 0.0, 1.0))

    return MicroTimingNaturalnessScore(
        score=score,
        kl_divergence=kl_div,
        fto_mean_ms=float(np.mean(ftos)),
        fto_median_ms=float(np.median(ftos)),
        fto_std_ms=std_fto,
        fto_count=len(ftos),
        ex_gaussian_params={"mu": mu, "sigma": sigma, "tau": tau},
        details={
            "lambda_param": lambda_param,
            "min_fto_ms": float(np.min(ftos)),
            "max_fto_ms": float(np.max(ftos)),
        },
    )


def calculate_mtns(
    fto_values_ms: Sequence[float],
    mu: float = 150.0,
    sigma: float = 80.0,
    tau: float = 350.0,
) -> float:
    """Calculate the Micro-Timing Naturalness Score (MTNS)."""
    if not fto_values_ms:
        return 0.80

    ftos = np.asarray(fto_values_ms, dtype=np.float64)
    n = len(ftos)
    if n == 1:
        diff = abs(ftos[0] - 200.0)
        return float(np.clip(1.0 - (diff / 1000.0), 0.0, 1.0))

    mean_fto = float(np.mean(ftos))
    std_fto = float(np.std(ftos))

    if std_fto < 20.0:
        return 0.35

    mean_penalty = abs(mean_fto - 250.0) / 1000.0
    score = 1.0 - 0.7 * min(1.0, mean_penalty)
    return float(np.clip(score, 0.0, 1.0))


# =============================================================================
# 4. Vocoder Artifact Index (VAI)
# =============================================================================


@dataclass
class VocoderArtifactIndex:
    """Result of Vocoder Artifact Index (VAI) evaluation."""

    score: float  # [0.0, 1.0] (0.0 = clean, 1.0 = heavy artifacts)
    clean_score: float  # [0.0, 1.0] = 1.0 - score
    spectral_kurtosis_score: float
    comb_filtering_score: float
    phase_discontinuity_score: float
    sibilant_smearing_score: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "clean_score": self.clean_score,
            "spectral_kurtosis_score": self.spectral_kurtosis_score,
            "comb_filtering_score": self.comb_filtering_score,
            "phase_discontinuity_score": self.phase_discontinuity_score,
            "sibilant_smearing_score": self.sibilant_smearing_score,
            "details": dict(self.details),
        }


def vocoder_artifact_index(audio: np.ndarray, sample_rate: int = 16000) -> VocoderArtifactIndex:
    """Evaluate Vocoder Artifact Index (VAI) detecting synthesis & DSP defects."""
    x = _ensure_audio_mono(audio)
    if x.size == 0 or sample_rate <= 0:
        return VocoderArtifactIndex(
            score=0.0,
            clean_score=1.0,
            spectral_kurtosis_score=0.0,
            comb_filtering_score=0.0,
            phase_discontinuity_score=0.0,
            sibilant_smearing_score=0.0,
            details={"warning": "empty audio"},
        )

    # 1. Kurtosis / Impulsivity Penalty (Robotic Buzz / Harsh Harmonics)
    variance = float(np.var(x)) + 1e-9
    kurt = float(np.mean((x - np.mean(x)) ** 4) / (variance**2))
    kurt_score = float(np.clip((kurt - 5.0) / 15.0, 0.0, 1.0))

    # 2. Phase Discontinuity & Sample Step Jumps
    diffs = np.abs(np.diff(x))
    jump_ratio = float(np.mean(diffs > 0.35))
    dur_sec = max(0.1, len(x) / sample_rate)
    n_jumps = int(np.sum(diffs > 0.35))
    phase_score = float(np.clip(max(10.0 * jump_ratio, (n_jumps / dur_sec) / 4.0), 0.0, 1.0))

    # 3. Comb Filtering (Periodic Spectral Ripples in STFT)
    nperseg = min(512, len(x))
    comb_score = 0.0
    if nperseg >= 64:
        try:
            _, _, zxx = signal.stft(x, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
            spec_mag = np.abs(zxx) ** 2
            active_cols = [col for col in range(spec_mag.shape[1]) if np.sum(spec_mag[:, col]) > 1e-9]
            comb_scores: list[float] = []
            for c in active_cols[::2]:
                frame_spec = spec_mag[:, c]
                log_spec = np.log(frame_spec + 1e-12)
                smooth_env = ndimage.gaussian_filter1d(log_spec, sigma=8)
                ripple = log_spec - smooth_env
                norm = np.sum(ripple**2)
                if norm > 1e-9:
                    corr = np.correlate(ripple, ripple, mode="full")[len(ripple) - 1 :] / norm
                    if len(corr) > 12:
                        sec_peak = float(np.max(corr[4 : min(64, len(corr) // 2)]))
                        comb_scores.append(sec_peak)
            if comb_scores:
                med_comb = float(np.median(comb_scores))
                comb_score = float(np.clip((med_comb - 0.55) / 0.35, 0.0, 1.0))
        except Exception:
            comb_score = 0.0

    # 4. Sibilant Smearing (High Frequency Transient Dispersion)
    hi_band = min(4000, int(sample_rate * 0.45))
    smear_score = 0.0
    if sample_rate >= 8000 and hi_band > 500:
        try:
            sos_hi = signal.butter(4, hi_band, btype="highpass", fs=sample_rate, output="sos")
            x_hi = signal.sosfilt(sos_hi, x)
            env_hi = np.abs(x_hi)
            b_l, a_l = signal.butter(2, 20.0, btype="lowpass", fs=sample_rate)
            env_smooth = signal.filtfilt(b_l, a_l, env_hi)
            peaks, _ = signal.find_peaks(env_smooth, distance=int(sample_rate * 0.1), prominence=0.05 * np.max(env_smooth))
            decay_times = []
            for p in peaks:
                end_p = min(len(env_smooth), p + int(sample_rate * 0.15))
                tail = env_smooth[p:end_p]
                if len(tail) > 10:
                    half_val = 0.5 * env_smooth[p]
                    half_indices = np.where(tail <= half_val)[0]
                    if len(half_indices) > 0:
                        decay_ms = half_indices[0] * 1000.0 / sample_rate
                        decay_times.append(decay_ms)
            if decay_times:
                med_decay = float(np.median(decay_times))
                smear_score = float(np.clip((med_decay - 35.0) / 45.0, 0.0, 1.0))
        except Exception:
            smear_score = 0.0

    composite_vai = float(
        np.clip(
            0.35 * kurt_score + 0.35 * phase_score + 0.15 * comb_score + 0.15 * smear_score,
            0.0,
            1.0,
        )
    )

    return VocoderArtifactIndex(
        score=composite_vai,
        clean_score=1.0 - composite_vai,
        spectral_kurtosis_score=kurt_score,
        comb_filtering_score=comb_score,
        phase_discontinuity_score=phase_score,
        sibilant_smearing_score=smear_score,
        details={
            "n_jumps": n_jumps,
            "kurtosis": kurt,
            "jumps_per_sec": n_jumps / dur_sec,
        },
    )


def calculate_vai(
    audio_samples: np.ndarray | None,
    sample_rate: int = 24000,
) -> float:
    """Calculate the Vocoder Artifact Index (VAI)."""
    if audio_samples is None or len(audio_samples) < 1024:
        return 0.05

    samples = _ensure_audio_mono(audio_samples)
    diffs = np.abs(np.diff(samples))
    jump_ratio = np.mean(diffs > 0.35)

    variance = np.var(samples) + 1e-9
    kurtosis = np.mean((samples - np.mean(samples)) ** 4) / (variance**2)
    kurtosis_penalty = max(0.0, (kurtosis - 6.0) / 20.0)

    vai = float(np.clip(10.0 * jump_ratio + kurtosis_penalty, 0.0, 1.0))
    return vai


# =============================================================================
# 5. Composite EVA-P Score
# =============================================================================


@dataclass
class EVAPScore:
    """Composite EVA-P Perceptual Realism Score.

    EVA_P_Score = 0.25*PEI + 0.25*BAP + 0.25*MTNS + 0.25*(1 - VAI)
    """

    score: float  # [0.0, 1.0]
    pei: float  # [0.0, 1.0]
    bap: float  # [0.0, 1.0]
    mtns: float  # [0.0, 1.0]
    vai: float  # [0.0, 1.0]
    vai_clean: float  # [0.0, 1.0] = 1 - VAI
    pei_result: ProsodicEntrainmentIndex | None = None
    bap_result: BiologicalAcousticPresence | None = None
    mtns_result: MicroTimingNaturalnessScore | None = None
    vai_result: VocoderArtifactIndex | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "pei": self.pei,
            "bap": self.bap,
            "mtns": self.mtns,
            "vai": self.vai,
            "vai_clean": self.vai_clean,
            "pei_result": self.pei_result.to_dict() if self.pei_result else None,
            "bap_result": self.bap_result.to_dict() if self.bap_result else None,
            "mtns_result": self.mtns_result.to_dict() if self.mtns_result else None,
            "vai_result": self.vai_result.to_dict() if self.vai_result else None,
            "details": dict(self.details),
        }


def eva_p_score(
    pei: float | ProsodicEntrainmentIndex,
    bap: float | BiologicalAcousticPresence,
    mtns: float | MicroTimingNaturalnessScore,
    vai: float | VocoderArtifactIndex,
) -> EVAPScore:
    """Compute the composite EVA-P score from its 4 components.

    Formula: EVA_P = 0.25*PEI + 0.25*BAP + 0.25*MTNS + 0.25*(1 - VAI).
    """
    pei_val = pei.score if isinstance(pei, ProsodicEntrainmentIndex) else float(pei)
    bap_val = bap.score if isinstance(bap, BiologicalAcousticPresence) else float(bap)
    mtns_val = mtns.score if isinstance(mtns, MicroTimingNaturalnessScore) else float(mtns)
    vai_val = vai.score if isinstance(vai, VocoderArtifactIndex) else float(vai)

    pei_val = float(np.clip(pei_val, 0.0, 1.0))
    bap_val = float(np.clip(bap_val, 0.0, 1.0))
    mtns_val = float(np.clip(mtns_val, 0.0, 1.0))
    vai_val = float(np.clip(vai_val, 0.0, 1.0))
    vai_clean = 1.0 - vai_val

    composite = float(np.clip(0.25 * pei_val + 0.25 * bap_val + 0.25 * mtns_val + 0.25 * vai_clean, 0.0, 1.0))

    return EVAPScore(
        score=composite,
        pei=pei_val,
        bap=bap_val,
        mtns=mtns_val,
        vai=vai_val,
        vai_clean=vai_clean,
        pei_result=pei if isinstance(pei, ProsodicEntrainmentIndex) else None,
        bap_result=bap if isinstance(bap, BiologicalAcousticPresence) else None,
        mtns_result=mtns if isinstance(mtns, MicroTimingNaturalnessScore) else None,
        vai_result=vai if isinstance(vai, VocoderArtifactIndex) else None,
        details={
            "formula": "0.25*PEI + 0.25*BAP + 0.25*MTNS + 0.25*(1 - VAI)",
            "weights": {"pei": 0.25, "bap": 0.25, "mtns": 0.25, "vai_clean": 0.25},
        },
    )


def compute_eva_p(
    pei: float | ProsodicEntrainmentIndex | None = None,
    bap: float | BiologicalAcousticPresence | None = None,
    mtns: float | MicroTimingNaturalnessScore | None = None,
    vai: float | VocoderArtifactIndex | None = None,
    weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    user_audio: np.ndarray | None = None,
    agent_audio: np.ndarray | None = None,
    sample_rate: int = 16000,
    bus_events: Sequence[BusEvent] | Sequence[dict[str, Any]] | None = None,
    trace: Trace | None = None,
    fto_values_ms: Sequence[float] | None = None,
    user_f0: Sequence[float] | None = None,
    agent_f0: Sequence[float] | None = None,
    user_rate: Sequence[float] | None = None,
    agent_rate: Sequence[float] | None = None,
) -> float | EVAPScore:
    """Compute composite EVA-P score."""
    if pei is not None and bap is not None and mtns is not None and vai is not None:
        p_val = pei.score if isinstance(pei, ProsodicEntrainmentIndex) else float(pei)
        b_val = bap.score if isinstance(bap, BiologicalAcousticPresence) else float(bap)
        m_val = mtns.score if isinstance(mtns, MicroTimingNaturalnessScore) else float(mtns)
        v_val = vai.score if isinstance(vai, VocoderArtifactIndex) else float(vai)
        w1, w2, w3, w4 = weights
        score = w1 * p_val + w2 * b_val + w3 * m_val + w4 * (1.0 - v_val)
        return float(np.clip(score, 0.0, 1.0))

    pei_res = prosodic_entrainment_index(
        user_f0=user_f0,
        agent_f0=agent_f0,
        user_rate=user_rate,
        agent_rate=agent_rate,
        sample_rate=sample_rate,
    )

    eval_audio = agent_audio if agent_audio is not None else user_audio
    if eval_audio is not None and eval_audio.size > 0:
        starts_ms: list[float] | None = None
        if bus_events is not None:
            starts_ms = [
                float(e.timestamp_ms if isinstance(e, BusEvent) else e.get("timestamp_ms", 0.0))
                for e in bus_events
                if (e.type if isinstance(e, BusEvent) else e.get("type")) in ("agent_speech_start", "user_speech_start")
            ]
        bap_res = biological_acoustic_presence(eval_audio, sample_rate, speech_starts_ms=starts_ms)
    else:
        bap_res = BiologicalAcousticPresence(
            score=0.80,
            breath_count=0,
            total_turns=0,
            breath_ratio=0.0,
            mean_breath_duration_ms=0.0,
            mean_breath_energy_dbfs=-120.0,
            per_turn_presence=[],
            details={"warning": "no audio supplied for BAP"},
        )

    ftos: list[float] = []
    if fto_values_ms is not None:
        ftos = list(fto_values_ms)
    elif trace is not None:
        ftos = extract_ftos_from_trace(trace)
    elif bus_events is not None:
        ftos = extract_ftos_from_events(bus_events)

    if ftos:
        mtns_res = micro_timing_naturalness_score(ftos)
    else:
        mtns_res = MicroTimingNaturalnessScore(
            score=0.80,
            kl_divergence=0.0,
            fto_mean_ms=0.0,
            fto_median_ms=0.0,
            fto_std_ms=0.0,
            fto_count=0,
            ex_gaussian_params={"mu": 150.0, "sigma": 120.0, "tau": 250.0},
            details={"warning": "no FTO events available"},
        )

    if eval_audio is not None and eval_audio.size > 0:
        vai_res = vocoder_artifact_index(eval_audio, sample_rate)
    else:
        vai_res = VocoderArtifactIndex(
            score=0.05,
            clean_score=0.95,
            spectral_kurtosis_score=0.0,
            comb_filtering_score=0.0,
            phase_discontinuity_score=0.0,
            sibilant_smearing_score=0.0,
            details={"warning": "no audio supplied for VAI"},
        )

    return eva_p_score(pei=pei_res, bap=bap_res, mtns=mtns_res, vai=vai_res)


def evaluate_perceptual_realism(
    agent_pitches: Sequence[float],
    user_pitches: Sequence[float],
    fto_values_ms: Sequence[float],
    user_wav_samples: np.ndarray | None = None,
    agent_wav_samples: np.ndarray | None = None,
    sample_rate: int = 16000,
) -> dict[str, float]:
    """Evaluate full perceptual realism suite across a conversation session."""
    pei = calculate_pei(agent_pitches, user_pitches)
    turn_starts = [max(0.0, fto) for fto in fto_values_ms]
    bap = calculate_bap(user_wav_samples, sample_rate, turn_starts)
    mtns = calculate_mtns(fto_values_ms)
    vai = calculate_vai(agent_wav_samples, sample_rate)
    eva_p = float(compute_eva_p(pei, bap, mtns, vai))

    return {
        "pei": pei,
        "bap": bap,
        "mtns": mtns,
        "vai": vai,
        "eva_p": eva_p,
    }


# =============================================================================
# 6. Audio Forensics Audit Primitives
# =============================================================================


def detect_phase_discontinuities(
    audio: np.ndarray,
    sample_rate: int,
    jump_threshold: float = 0.20,
) -> dict[str, Any]:
    """Detect zero-crossing phase discontinuities and abrupt sample steps in audio."""
    x = _ensure_audio_mono(audio)
    if x.size <= 1 or sample_rate <= 0:
        return {
            "discontinuity_count": 0,
            "max_jump": 0.0,
            "rate_per_second": 0.0,
            "jump_indices": [],
            "jump_timestamps_ms": [],
        }

    diffs = np.abs(np.diff(x))
    jump_indices = np.where(diffs > jump_threshold)[0]
    dur_sec = max(0.001, len(x) / sample_rate)

    return {
        "discontinuity_count": int(len(jump_indices)),
        "max_jump": float(np.max(diffs)) if len(diffs) > 0 else 0.0,
        "rate_per_second": float(len(jump_indices) / dur_sec),
        "jump_indices": jump_indices.tolist(),
        "jump_timestamps_ms": (jump_indices * 1000.0 / sample_rate).tolist(),
    }


def detect_dc_offset(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.005,
    window_ms: float = 100.0,
) -> dict[str, Any]:
    """Detect DC offset (global mean bias and rolling local baseline drift)."""
    x = _ensure_audio_mono(audio)
    if x.size == 0 or sample_rate <= 0:
        return {
            "mean_dc": 0.0,
            "max_rolling_dc": 0.0,
            "has_dc_offset": False,
            "dc_dbfs": -120.0,
        }

    mean_dc = float(np.mean(x))
    win_len = max(16, int(sample_rate * window_ms / 1000.0))

    if len(x) >= win_len:
        rolling_mean = ndimage.uniform_filter1d(x, size=win_len)
        max_rolling_dc = float(np.max(np.abs(rolling_mean)))
    else:
        max_rolling_dc = abs(mean_dc)

    has_dc = bool((abs(mean_dc) > threshold) or (max_rolling_dc > threshold * 2.0))
    dc_dbfs = float(20.0 * math.log10(max(abs(mean_dc), 1e-9)))

    return {
        "mean_dc": mean_dc,
        "max_rolling_dc": max_rolling_dc,
        "has_dc_offset": has_dc,
        "dc_dbfs": dc_dbfs,
    }


def detect_unpadded_silence(
    audio: np.ndarray,
    sample_rate: int,
    min_duration_ms: float = 50.0,
    threshold: float = 1e-6,
) -> dict[str, Any]:
    """Detect unpadded blocks of exact digital silence (zeros) and abrupt boundary cuts."""
    x = _ensure_audio_mono(audio)
    if x.size == 0 or sample_rate <= 0:
        return {
            "silence_block_count": 0,
            "total_silence_duration_ms": 0.0,
            "longest_block_ms": 0.0,
            "hard_cut_count": 0,
            "blocks": [],
        }

    is_zero = np.abs(x) <= threshold
    changes = np.diff(np.concatenate(([False], is_zero, [False])).astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    min_samples = int(min_duration_ms * sample_rate / 1000.0)
    blocks: list[dict[str, Any]] = []
    hard_cuts = 0

    for s, e in zip(starts, ends, strict=True):
        dur_samples = e - s
        if dur_samples >= min_samples:
            dur_ms = dur_samples * 1000.0 / sample_rate
            start_ms = s * 1000.0 / sample_rate
            end_ms = e * 1000.0 / sample_rate

            step_in = float(abs(x[s - 1])) if s > 0 else 0.0
            step_out = float(abs(x[e])) if e < len(x) else 0.0
            is_hard_cut = (step_in > 0.05) or (step_out > 0.05)
            if is_hard_cut:
                hard_cuts += 1

            blocks.append({
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": dur_ms,
                "step_in": step_in,
                "step_out": step_out,
                "is_hard_cut": is_hard_cut,
            })

    total_silence_ms = sum(b["duration_ms"] for b in blocks)
    longest_ms = max((b["duration_ms"] for b in blocks), default=0.0)

    return {
        "silence_block_count": len(blocks),
        "total_silence_duration_ms": total_silence_ms,
        "longest_block_ms": longest_ms,
        "hard_cut_count": hard_cuts,
        "blocks": blocks,
    }


def audit_audio_forensics(
    audio: np.ndarray | str | Path,
    sample_rate: int = 16000,
    bus_events: Sequence[BusEvent] | Sequence[dict[str, Any]] | None = None,
    trace: Trace | None = None,
) -> dict[str, Any]:
    """Run a complete audio forensics and EVA-P perceptual realism audit."""
    if isinstance(audio, (str, Path)):
        loaded = read_wav_mono(audio)
        if loaded is None:
            return {"error": f"Failed to read WAV file: {audio}"}
        pcm, sr = loaded
    else:
        pcm = _ensure_audio_mono(audio)
        sr = sample_rate

    phase_disc = detect_phase_discontinuities(pcm, sr)
    dc_off = detect_dc_offset(pcm, sr)
    silence = detect_unpadded_silence(pcm, sr)

    eva_p = compute_eva_p(agent_audio=pcm, sample_rate=sr, bus_events=bus_events, trace=trace)

    eva_p_dict = eva_p.to_dict() if isinstance(eva_p, EVAPScore) else {"score": eva_p}

    return {
        "audio_stats": {
            "duration_ms": len(pcm) * 1000.0 / sr if sr > 0 else 0.0,
            "sample_rate": sr,
            "peak_abs": float(np.max(np.abs(pcm))) if len(pcm) > 0 else 0.0,
            "rms_dbfs": float(20.0 * math.log10(max(np.sqrt(np.mean(pcm**2)), 1e-9))) if len(pcm) > 0 else -120.0,
        },
        "phase_discontinuities": phase_disc,
        "dc_offset": dc_off,
        "unpadded_silence": silence,
        "eva_p": eva_p_dict,
    }
