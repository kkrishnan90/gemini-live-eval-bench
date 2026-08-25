"""Unit tests for eval_metrics.perceptual (EVA-P Perceptual Realism Suite & Audio Forensics)."""

from pathlib import Path

import numpy as np
import pytest
from eval_metrics.perceptual import (
    BiologicalAcousticPresence,
    EVAPScore,
    MicroTimingNaturalnessScore,
    ProsodicEntrainmentIndex,
    VocoderArtifactIndex,
    audit_audio_forensics,
    biological_acoustic_presence,
    calculate_bap,
    calculate_mtns,
    calculate_pei,
    calculate_vai,
    compute_eva_p,
    detect_breath_marker,
    detect_dc_offset,
    detect_phase_discontinuities,
    detect_unpadded_silence,
    evaluate_perceptual_realism,
    eva_p_score,
    extract_f0,
    extract_ftos_from_events,
    extract_ftos_from_trace,
    extract_speaking_rate,
    micro_timing_naturalness_score,
    prosodic_entrainment_index,
    read_wav_mono,
    turn_f0,
    vocoder_artifact_index,
)
from eval_metrics.trace import Trace, TurnRecord
from eval_schemas import BusEvent


# =============================================================================
# 1. Prosodic Entrainment Index (PEI) Tests
# =============================================================================


def test_calculate_pei_correlated():
    # Positively correlated pitches across turns
    agent_pitches = [120.0, 130.0, 140.0, 150.0, 160.0]
    user_pitches = [180.0, 195.0, 210.0, 225.0, 240.0]
    pei = calculate_pei(agent_pitches, user_pitches)
    assert 0.95 <= pei <= 1.0


def test_calculate_pei_anticorrelated():
    # Negatively correlated pitches
    agent_pitches = [120.0, 130.0, 140.0, 150.0, 160.0]
    user_pitches = [240.0, 225.0, 210.0, 195.0, 180.0]
    pei = calculate_pei(agent_pitches, user_pitches)
    assert 0.0 <= pei <= 0.1


def test_calculate_pei_with_speaking_rate():
    agent_pitches = [120.0, 130.0, 140.0, 150.0]
    user_pitches = [180.0, 195.0, 210.0, 225.0]
    agent_rates = [2.0, 2.5, 3.0, 3.5]
    user_rates = [2.2, 2.6, 3.1, 3.6]
    pei = calculate_pei(agent_pitches, user_pitches, agent_rates, user_rates)
    assert 0.90 <= pei <= 1.0


def test_prosodic_entrainment_index_dynamic_convergence():
    # Converging pitches: distance shrinks over turns from 70Hz to 0Hz
    user_f0 = [220.0, 210.0, 200.0, 190.0, 180.0]
    agent_f0 = [150.0, 160.0, 170.0, 180.0, 180.0]
    user_rate = [3.5, 3.2, 3.0, 2.8, 2.7]
    agent_rate = [2.0, 2.3, 2.6, 2.7, 2.7]

    res = prosodic_entrainment_index(
        user_f0=user_f0,
        agent_f0=agent_f0,
        user_rate=user_rate,
        agent_rate=agent_rate,
    )

    assert isinstance(res, ProsodicEntrainmentIndex)
    assert 0.80 <= res.score <= 1.0
    assert res.dynamic_convergence >= 0.80
    assert res.to_dict()["score"] == res.score


def test_prosodic_entrainment_index_divergence():
    # Diverging pitches: distance widens over turns
    user_f0 = [180.0, 190.0, 200.0, 210.0, 220.0]
    agent_f0 = [180.0, 170.0, 160.0, 150.0, 140.0]
    res = prosodic_entrainment_index(user_f0=user_f0, agent_f0=agent_f0)
    assert res.score <= 0.40
    assert res.dynamic_convergence <= 0.30


def test_prosodic_entrainment_index_insufficient_turns():
    res = prosodic_entrainment_index(user_f0=[180.0], agent_f0=[150.0])
    assert res.score == 0.75
    assert res.f0_correlation is None


def test_f0_and_rate_extraction():
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5))
    # 200 Hz pure sine wave with Hanning envelope
    sine = np.sin(2 * np.pi * 200.0 * t) * np.hanning(len(t))
    f0_est = turn_f0(sine, sr)
    assert f0_est is not None
    assert 190.0 <= f0_est <= 210.0

    # Speaking rate on text
    rate_txt = extract_speaking_rate(sine, sr, text="hello this is a test speech", duration_s=2.0)
    assert rate_txt == 3.0


# =============================================================================
# 2. Biological Acoustic Presence (BAP) Tests
# =============================================================================


def test_calculate_bap_with_breaths():
    sample_rate = 16000
    total_samples = sample_rate * 2
    audio = np.random.normal(0, 500, total_samples).astype(np.int16)  # ~ -36 dBFS

    turn_starts = [500.0, 1200.0]  # ms
    bap = calculate_bap(audio, sample_rate, turn_starts)
    assert 0.7 <= bap <= 1.0


def test_detect_breath_marker_real_and_silence():
    sr = 16000
    # 200ms of quiet broadband noise simulating inspiratory intake
    noise = np.random.normal(0, 0.02, int(sr * 0.20))  # ~ -34 dBFS
    res_breath = detect_breath_marker(noise, sr)
    assert res_breath["detected"] is True
    assert res_breath["duration_ms"] >= 40.0

    # Digital black / pure silence
    silence = np.zeros(int(sr * 0.20), dtype=np.float64)
    res_sil = detect_breath_marker(silence, sr)
    assert res_sil["detected"] is False


def test_biological_acoustic_presence_full():
    sr = 16000
    # Audio with 2 speech onsets at 500ms and 1500ms
    audio = np.zeros(int(sr * 2.0), dtype=np.float64)
    # Insert pre-speech breath before turn 1 (200-500ms)
    audio[int(sr * 0.2) : int(sr * 0.5)] = np.random.normal(0, 0.02, int(sr * 0.3))
    # Turn 1 speech (500-1000ms)
    audio[int(sr * 0.5) : int(sr * 1.0)] = np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, int(sr * 0.5))) * 0.3
    # Insert pre-speech breath before turn 2 (1200-1500ms)
    audio[int(sr * 1.2) : int(sr * 1.5)] = np.random.normal(0, 0.02, int(sr * 0.3))
    # Turn 2 speech (1500-2000ms)
    audio[int(sr * 1.5) : int(sr * 2.0)] = np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, int(sr * 0.5))) * 0.3

    res = biological_acoustic_presence(audio, sr, speech_starts_ms=[500.0, 1500.0])
    assert isinstance(res, BiologicalAcousticPresence)
    assert res.breath_count == 2
    assert res.breath_ratio == 1.0
    assert 0.80 <= res.score <= 1.0
    assert res.to_dict()["breath_count"] == 2


# =============================================================================
# 3. Micro-Timing Naturalness Score (MTNS) Tests
# =============================================================================


def test_calculate_mtns_human_like():
    # Human-like FTOs centered around 200ms with positive skew
    ftos = [180.0, 210.0, 195.0, 250.0, 420.0, 150.0]
    mtns = calculate_mtns(ftos)
    assert 0.8 <= mtns <= 1.0


def test_calculate_mtns_rigid_constant_penalized():
    # Robotically constant FTOs (exact 500ms every turn)
    ftos = [500.0, 500.0, 500.0, 500.0, 500.0]
    mtns = calculate_mtns(ftos)
    assert mtns <= 0.40


def test_micro_timing_naturalness_score_kl():
    # Biological Ex-Gaussian like FTOs
    ftos = [120.0, 160.0, 190.0, 220.0, 310.0, 450.0, 140.0, 200.0]
    res = micro_timing_naturalness_score(ftos)
    assert isinstance(res, MicroTimingNaturalnessScore)
    assert 0.80 <= res.score <= 1.0
    assert res.kl_divergence < 1.0
    assert res.fto_count == len(ftos)

    # Extreme robotic constant
    rigid_res = micro_timing_naturalness_score([600.0, 600.0, 600.0, 600.0])
    assert rigid_res.score <= 0.40


def test_extract_ftos_from_trace_and_events():
    # Test FTO extraction from BusEvent objects
    events = [
        BusEvent(type="user_speech_start", timestamp_ms=100.0),
        BusEvent(type="user_speech_end", timestamp_ms=1000.0),
        BusEvent(type="agent_speech_start", timestamp_ms=1200.0),
        BusEvent(type="agent_speech_end", timestamp_ms=3000.0),
        BusEvent(type="user_speech_start", timestamp_ms=3250.0),
        BusEvent(type="user_speech_end", timestamp_ms=4000.0),
        BusEvent(type="agent_speech_start", timestamp_ms=4180.0),
    ]
    ftos = extract_ftos_from_events(events)
    assert ftos == [200.0, 250.0, 180.0]

    # Test FTO extraction from Trace
    turn1 = TurnRecord(index=1, user_start_ms=100.0, user_end_ms=1000.0, agent_start_ms=1200.0, agent_end_ms=3000.0)
    turn2 = TurnRecord(index=2, user_start_ms=3250.0, user_end_ms=4000.0, agent_start_ms=4180.0, agent_end_ms=5000.0)
    trace = Trace(turns=[turn1, turn2])
    trace_ftos = extract_ftos_from_trace(trace)
    assert trace_ftos == [200.0, 180.0]


# =============================================================================
# 4. Vocoder Artifact Index (VAI) Tests
# =============================================================================


def test_calculate_vai_clean():
    t = np.linspace(0, 1, 24000)
    sine = (np.sin(2 * np.pi * 440 * t) * 15000).astype(np.int16)
    vai = calculate_vai(sine, 24000)
    assert vai <= 0.20


def test_vocoder_artifact_index_clean_vs_glitch():
    sr = 16000
    t = np.linspace(0, 1.0, sr)
    # Clean speech-like harmonic signal
    clean_audio = np.sin(2 * np.pi * 300 * t) * 0.3
    res_clean = vocoder_artifact_index(clean_audio, sr)
    assert isinstance(res_clean, VocoderArtifactIndex)
    assert res_clean.score <= 0.25
    assert res_clean.clean_score >= 0.75

    # Audio with large phase jumps / clicks
    glitch_audio = clean_audio.copy()
    glitch_audio[1000] += 0.8
    glitch_audio[3000] -= 0.8
    glitch_audio[5000] += 0.8
    glitch_audio[8000] -= 0.8
    glitch_audio[12000] += 0.8
    res_glitch = vocoder_artifact_index(glitch_audio, sr)
    assert res_glitch.phase_discontinuity_score > 0.40
    assert res_glitch.score > res_clean.score


# =============================================================================
# 5. Composite EVA-P Score Tests
# =============================================================================


def test_compute_eva_p():
    eva_p = compute_eva_p(pei=0.9, bap=0.85, mtns=0.88, vai=0.05)
    assert 0.80 <= eva_p <= 1.0


def test_eva_p_score_composite_formula():
    pei_obj = ProsodicEntrainmentIndex(
        score=0.80,
        f0_correlation=0.9,
        rate_correlation=0.8,
        dynamic_convergence=0.85,
        user_f0=[180.0],
        agent_f0=[150.0],
        user_rate=[3.0],
        agent_rate=[2.8],
    )
    bap_obj = BiologicalAcousticPresence(
        score=0.90,
        breath_count=3,
        total_turns=4,
        breath_ratio=0.75,
        mean_breath_duration_ms=180.0,
        mean_breath_energy_dbfs=-32.0,
        per_turn_presence=[True, True, True, False],
    )
    mtns_obj = MicroTimingNaturalnessScore(
        score=0.84,
        kl_divergence=0.35,
        fto_mean_ms=210.0,
        fto_median_ms=195.0,
        fto_std_ms=110.0,
        fto_count=4,
        ex_gaussian_params={"mu": 150.0, "sigma": 120.0, "tau": 250.0},
    )
    vai_obj = VocoderArtifactIndex(
        score=0.08,
        clean_score=0.92,
        spectral_kurtosis_score=0.05,
        comb_filtering_score=0.04,
        phase_discontinuity_score=0.0,
        sibilant_smearing_score=0.1,
    )

    comp = eva_p_score(pei=pei_obj, bap=bap_obj, mtns=mtns_obj, vai=vai_obj)
    assert isinstance(comp, EVAPScore)

    # Expected: 0.25*0.80 + 0.25*0.90 + 0.25*0.84 + 0.25*(1 - 0.08) = 0.20 + 0.225 + 0.21 + 0.23 = 0.865
    expected = 0.25 * 0.80 + 0.25 * 0.90 + 0.25 * 0.84 + 0.25 * 0.92
    assert abs(comp.score - expected) < 1e-6
    assert comp.vai_clean == 0.92
    assert comp.to_dict()["score"] == comp.score


def test_evaluate_perceptual_realism():
    res = evaluate_perceptual_realism(
        agent_pitches=[120.0, 130.0, 140.0],
        user_pitches=[180.0, 195.0, 210.0],
        fto_values_ms=[190.0, 220.0, 310.0],
    )
    assert "eva_p" in res
    assert "pei" in res
    assert "bap" in res
    assert "mtns" in res
    assert "vai" in res


# =============================================================================
# 6. Audio Forensics Tests
# =============================================================================


def test_detect_phase_discontinuities():
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5))
    clean = np.sin(2 * np.pi * 400 * t) * 0.3
    res_clean = detect_phase_discontinuities(clean, sr)
    assert res_clean["discontinuity_count"] == 0

    glitch = clean.copy()
    glitch[1000] += 0.6  # sharp jump
    glitch[2000] -= 0.6
    res_glitch = detect_phase_discontinuities(glitch, sr)
    assert res_glitch["discontinuity_count"] >= 2
    assert res_glitch["max_jump"] >= 0.5


def test_detect_dc_offset():
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5))
    clean = np.sin(2 * np.pi * 400 * t) * 0.3
    res_clean = detect_dc_offset(clean, sr)
    assert res_clean["has_dc_offset"] is False

    biased = clean + 0.04
    res_biased = detect_dc_offset(biased, sr)
    assert res_biased["has_dc_offset"] is True
    assert abs(res_biased["mean_dc"] - 0.04) < 1e-3


def test_detect_unpadded_silence():
    sr = 16000
    t = np.linspace(0, 1.0, sr)
    audio = np.sin(2 * np.pi * 400 * t) * 0.5
    # Insert 100ms unpadded digital zero block with hard cuts
    start_sil = int(sr * 0.3)
    end_sil = int(sr * 0.4)
    audio[start_sil:end_sil] = 0.0

    res = detect_unpadded_silence(audio, sr, min_duration_ms=50.0)
    assert res["silence_block_count"] == 1
    assert res["hard_cut_count"] >= 1
    assert abs(res["total_silence_duration_ms"] - 100.0) < 5.0


def test_audit_audio_forensics_end_to_end(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 1.0, sr)
    pcm = np.sin(2 * np.pi * 300 * t) * 0.4

    audit = audit_audio_forensics(pcm, sample_rate=sr)
    assert "audio_stats" in audit
    assert "phase_discontinuities" in audit
    assert "dc_offset" in audit
    assert "unpadded_silence" in audit
    assert "eva_p" in audit
    assert 0.0 <= audit["eva_p"]["score"] <= 1.0


def test_read_wav_mono_roundtrip(tmp_path: Path):
    import wave
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5))
    samples = (np.sin(2 * np.pi * 440.0 * t) * 20000).astype(np.int16)
    wav_file = tmp_path / "test.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    loaded = read_wav_mono(wav_file)
    assert loaded is not None
    pcm, rate = loaded
    assert rate == sr
    assert len(pcm) == len(samples)
    assert np.max(np.abs(pcm)) <= 1.0


def test_audio_forensics_audit_trial_dir(tmp_path: Path):
    import wave
    from scripts.audio_forensics_audit import audit_trial_directory, format_text_report

    sr = 16000
    t = np.linspace(0, 1.0, sr)
    user_samples = (np.sin(2 * np.pi * 200.0 * t) * 15000).astype(np.int16)
    agent_samples = (np.sin(2 * np.pi * 300.0 * t) * 15000).astype(np.int16)

    with wave.open(str(tmp_path / "user.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(user_samples.tobytes())

    with wave.open(str(tmp_path / "agent.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(agent_samples.tobytes())

    events_file = tmp_path / "bus_events.jsonl"
    events_file.write_text(
        '{"type": "user_speech_start", "timestamp_ms": 100.0}\n'
        '{"type": "user_speech_end", "timestamp_ms": 1000.0}\n'
        '{"type": "agent_speech_start", "timestamp_ms": 1200.0}\n'
        '{"type": "agent_speech_end", "timestamp_ms": 2500.0}\n'
    )

    report = audit_trial_directory(tmp_path)
    assert report["trial_dir"] == str(tmp_path)
    assert report["status"] in ("PASS", "FAIL")
    assert len(report["files"]) == 2
    assert "eva_p" in report
    assert report["fto_count"] == 1

    text_rep = format_text_report(report)
    assert "AUDIO FORENSICS & EVA-P PERCEPTUAL REALISM AUDIT" in text_rep
    assert "Prosodic Entrainment Index" in text_rep

