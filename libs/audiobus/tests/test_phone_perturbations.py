"""Unit tests for Phase 3 phone perturbations: AMR-WB / G.711 codec transcoding,
Gilbert-Elliott burst packet loss modeling, and Cellular / VoIP network jitter simulation.
"""

from __future__ import annotations

import numpy as np
import pytest
from audiobus.perturb import (
    AgcStage,
    ALawStage,
    AmrWbStage,
    DropStage,
    G711Stage,
    GilbertElliottDropStage,
    JitterStage,
    MicChannelStage,
    MuLawStage,
    NetworkJitterStage,
    NoiseStage,
    RoomStage,
    VolumeFluctuationStage,
    alaw_decode,
    alaw_encode,
    build_chain,
    chain_and_directives,
)
from eval_schemas import DegradationSpec, NoiseSpec, PerturbationSpec

RATE = 16_000
CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz


def _sine_pcm(freq_hz: float, duration_s: float = 0.5, amp: float = 8000.0) -> bytes:
    t = np.arange(int(RATE * duration_s)) / RATE
    return (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16).tobytes()


def _speech_standin(duration_s: float = 2.0, seed: int = 42, target_rms: float = 3000.0) -> bytes:
    n = int(RATE * duration_s)
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, d=1.0 / RATE)
    spectrum[(freqs < 300) | (freqs > 3400)] = 0.0
    x = np.fft.irfft(spectrum, n=n)
    x *= target_rms / np.sqrt(np.mean(x**2))
    return np.clip(np.rint(x), -32768, 32767).astype(np.int16).tobytes()


def _rms(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


# ------------------------------------------------------------------- G.711 A-law


class TestALaw:
    def test_alaw_encode_decode_roundtrip_error_bounded(self):
        x = np.linspace(-32000, 32000, 4001).astype(np.int16)
        codes = alaw_encode(x)
        assert codes.dtype == np.uint8
        back = alaw_decode(codes).astype(np.int32)
        # Quantization error is bounded by segment step (<= 1024 at full scale)
        assert np.max(np.abs(back - x.astype(np.int32))) <= 1024

    def test_alaw_stage_audio_preserves_audible_and_cuts_high(self):
        pcm_1k = _sine_pcm(1000.0, duration_s=0.2)
        out_1k = ALawStage().transform(pcm_1k)
        assert _rms(out_1k) == pytest.approx(_rms(pcm_1k), rel=0.10)

        pcm_6k = _sine_pcm(6000.0, duration_s=0.2)
        out_6k = ALawStage().transform(pcm_6k)
        assert _rms(out_6k) < 0.15 * _rms(pcm_6k)

    def test_g711_stage_wrapper(self):
        stage_mu = G711Stage(law="mu")
        stage_a = G711Stage(law="a")
        chunk = _sine_pcm(1000.0, duration_s=0.02)
        assert len(stage_mu.transform(chunk)) == len(chunk)
        assert len(stage_a.transform(chunk)) == len(chunk)
        with pytest.raises(ValueError, match="companding law"):
            G711Stage(law="unknown")


# ------------------------------------------------------------------- AMR-WB Codec


class TestAmrWbStage:
    def test_amr_wb_passband_characteristics(self):
        stage = AmrWbStage(mode="12.65k", seed=10)
        # 1 kHz and 5 kHz are inside the 50 Hz - 7000 Hz wideband passband
        pcm_1k = _sine_pcm(1000.0, duration_s=0.5)
        out_1k = stage.transform(pcm_1k)
        assert _rms(out_1k) == pytest.approx(_rms(pcm_1k), rel=0.15)

        stage.reset()
        pcm_5k = _sine_pcm(5000.0, duration_s=0.5)
        out_5k = stage.transform(pcm_5k)
        assert _rms(out_5k) == pytest.approx(_rms(pcm_5k), rel=0.25)

        # 7.6 kHz is outside the 7 kHz AMR-WB cutoff -> heavily attenuated
        stage.reset()
        pcm_76k = _sine_pcm(7600.0, duration_s=0.5)
        out_76k = stage.transform(pcm_76k)
        assert _rms(out_76k) < 0.25 * _rms(pcm_76k)

    def test_amr_wb_chunked_streaming_seamless(self):
        speech = _speech_standin(duration_s=1.0, seed=7)
        stage_whole = AmrWbStage(seed=12)
        ref = stage_whole.transform(speech)

        stage_chunked = AmrWbStage(seed=12)
        parts = []
        chunk_len = 2 * CHUNK_SAMPLES
        for i in range(0, len(speech), chunk_len):
            parts.append(stage_chunked.transform(speech[i : i + chunk_len]))
        stream = b"".join(parts)

        assert len(stream) == len(ref)
        # State carry preserves audio continuity across chunks
        assert _rms(stream) == pytest.approx(_rms(ref), rel=0.05)

    def test_amr_wb_preserves_speech_energy_and_band(self):
        speech = _speech_standin(duration_s=1.5, seed=99, target_rms=4000.0)
        stage = AmrWbStage(mode="12.65k", seed=5)
        out = stage.transform(speech)
        # Wideband speech energy is preserved across transcoding
        assert _rms(out) == pytest.approx(_rms(speech), rel=0.15)

    def test_amr_wb_seed_determinism_and_reset(self):
        speech = _speech_standin(duration_s=0.5, seed=1)
        s1 = AmrWbStage(seed=42)
        s2 = AmrWbStage(seed=42)
        first = s1.transform(speech)
        assert first == s2.transform(speech)

        s1.reset()
        assert s1.transform(speech) == first


# ------------------------------------------------------------------- Gilbert-Elliott Loss


class TestGilbertElliottDropStage:
    def _chunks(self, n: int = 500) -> list[bytes]:
        rng = np.random.default_rng(13)
        return [(rng.standard_normal(CHUNK_SAMPLES) * 4000).astype(np.int16).tobytes() for _ in range(n)]

    def test_burst_packet_loss_clustering(self):
        chunks = self._chunks(1000)
        stage = GilbertElliottDropStage(p_gb=0.03, p_bg=0.20, seed=42)
        outs = [stage.transform(c) for c in chunks]

        dropped = [o != c for o, c in zip(outs, chunks, strict=True)]
        assert any(dropped)

        # Count runs of consecutive drops (bursts)
        burst_lengths = []
        current = 0
        for d in dropped:
            if d:
                current += 1
            elif current > 0:
                burst_lengths.append(current)
                current = 0
        if current > 0:
            burst_lengths.append(current)

        assert burst_lengths
        # Burst length in Gilbert-Elliott should have instances > 1 (clustering)
        assert max(burst_lengths) >= 2
        mean_burst = sum(burst_lengths) / len(burst_lengths)
        assert 1.5 <= mean_burst <= 9.0

    def test_plc_attenuation_decay(self):
        chunk = _sine_pcm(1000.0, duration_s=0.02)
        # Always Bad state with 100% loss
        stage = GilbertElliottDropStage(p_gb=1.0, p_bg=0.0, seed=0)
        # Prime with one good chunk
        stage._state = GilbertElliottDropStage.STATE_GOOD
        stage._prev = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        stage._state = GilbertElliottDropStage.STATE_BAD

        d1 = np.frombuffer(stage.transform(chunk), dtype=np.int16).astype(np.float64)
        d2 = np.frombuffer(stage.transform(chunk), dtype=np.int16).astype(np.float64)
        d3 = np.frombuffer(stage.transform(chunk), dtype=np.int16).astype(np.float64)

        ref = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        assert d1 == pytest.approx(ref * 0.5, abs=1.0)
        assert d2 == pytest.approx(ref * 0.25, abs=1.0)
        assert d3 == pytest.approx(ref * 0.125, abs=1.0)

    def test_drop_pct_initialization(self):
        stage = GilbertElliottDropStage(drop_pct=5.0, mean_burst_chunks=4.0, seed=17)
        assert stage.p_bg == pytest.approx(0.25)
        assert 0.01 <= stage.p_gb <= 0.03

    def test_determinism_and_reset(self):
        chunks = self._chunks(200)
        s1 = GilbertElliottDropStage(p_gb=0.05, p_bg=0.3, seed=8)
        s2 = GilbertElliottDropStage(p_gb=0.05, p_bg=0.3, seed=8)
        out1 = [s1.transform(c) for c in chunks]
        out2 = [s2.transform(c) for c in chunks]
        assert out1 == out2

        s1.reset()
        assert [s1.transform(c) for c in chunks] == out1


# ------------------------------------------------------------------- Cellular / VoIP Jitter


class TestNetworkJitterSimulation:
    def _chunks(self, n: int = 300) -> list[bytes]:
        return [i.to_bytes(2, "little") * CHUNK_SAMPLES for i in range(n)]

    def test_voip_jitter_preserves_bytes_and_order(self):
        stage = JitterStage(max_jitter_ms=60.0, seed=5, profile="voip")
        ins = self._chunks(100)
        outs = [stage.transform(c) for c in ins]
        emitted = b"".join(outs)
        full = b"".join(ins)
        assert full.startswith(emitted)
        assert any(o == b"" for o in outs)  # queueing occurred
        assert any(len(o) > len(ins[0]) for o in outs)  # burst arrival on catch-up

    def test_cellular_jitter_spike_bursts(self):
        stage = NetworkJitterStage(max_jitter_ms=80.0, seed=7, profile="cellular")
        ins = self._chunks(150)
        outs = [stage.transform(c) for c in ins]
        emitted = b"".join(outs)
        full = b"".join(ins)
        assert full.startswith(emitted)
        assert any(o == b"" for o in outs)
        assert any(len(o) >= 2 * len(ins[0]) for o in outs)

    def test_jitter_reset_clears_queue(self):
        stage = NetworkJitterStage(max_jitter_ms=60.0, seed=12, profile="cellular")
        ins = self._chunks(50)
        out1 = [stage.transform(c) for c in ins]
        stage.reset()
        out2 = [stage.transform(c) for c in ins]
        assert out1 == out2


# ------------------------------------------------------------------- Chain Builder Integration


class TestPhase3ChainIntegration:
    def test_amr_wb_and_gilbert_elliott_chain_order(self):
        spec = PerturbationSpec(
            id="p3-full",
            degradation=DegradationSpec(
                codec="amr-wb",
                burst_loss=True,
                p_gb=0.02,
                p_bg=0.25,
                jitter_ms=40.0,
                jitter_profile="cellular",
                volume_fluctuation=True,
            ),
            seed=42,
        )
        chain, _ = chain_and_directives(spec, scene=True)
        types = [type(s) for s in chain.stages]
        assert types == [
            RoomStage,
            AgcStage,
            MicChannelStage,
            AmrWbStage,
            GilbertElliottDropStage,
            JitterStage,
            VolumeFluctuationStage,
        ]

    def test_alaw_codec_chain(self):
        spec = PerturbationSpec(
            id="p3-alaw",
            degradation=DegradationSpec(codec="alaw"),
            seed=10,
        )
        chain = build_chain(spec, scene=False)
        assert len(chain.stages) == 1
        assert isinstance(chain.stages[0], ALawStage)
