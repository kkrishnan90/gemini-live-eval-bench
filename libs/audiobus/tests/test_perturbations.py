"""Phase-11 perturbation stages: noise, μ-law, drops, jitter, chain mapping."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
from audiobus.perturb import (
    SPEECH_REF_RMS_DEFAULT,
    DropStage,
    JitterStage,
    MuLawStage,
    NoiseStage,
    chain_and_directives,
    load_bed,
    mulaw_decode,
    mulaw_encode,
    resolve_bed_path,
)
from eval_schemas import BargeInSpec, DegradationSpec, NoiseSpec, PerturbationSpec

RATE = 16_000
CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz


def rms(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


def make_bed(n_samples: int = RATE, seed: int = 3, amp: float = 4000.0) -> bytes:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n_samples) * amp).clip(-32000, 32000).astype(np.int16).tobytes()


def speech_shaped(duration_s: float = 5.0, seed: int = 11, target_rms: float = 3000.0) -> bytes:
    """Speech-band (300–3000 Hz) noise at a known RMS — a speech stand-in."""
    n = int(RATE * duration_s)
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, d=1.0 / RATE)
    spectrum[(freqs < 300) | (freqs > 3000)] = 0.0
    x = np.fft.irfft(spectrum, n=n)
    x *= target_rms / np.sqrt(np.mean(x**2))
    return x.astype(np.int16).tobytes()


def write_wav(path: Path, pcm: bytes, rate: int = RATE, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return path


# ------------------------------------------------------------------- noise


class TestNoiseStage:
    def test_snr_within_tolerance_over_speech_shaped_signal(self):
        speech = speech_shaped(5.0, target_rms=3000.0)
        for target_snr in (0.0, 10.0, 20.0):
            stage = NoiseStage(make_bed(), target_snr, speech_ref_rms=rms(speech))
            out = np.frombuffer(stage.transform(speech), dtype=np.int16).astype(np.float64)
            clean = np.frombuffer(speech, dtype=np.int16).astype(np.float64)
            noise = out - clean  # additive mixing (no clipping at these levels)
            measured = 20.0 * np.log10(rms(speech) / np.sqrt(np.mean(noise**2)))
            assert measured == pytest.approx(target_snr, abs=1.5)

    def test_bed_position_continuous_across_calls(self):
        # Two consecutive chunk transforms must equal one double-length
        # transform: the bed continues seamlessly, no restart click.
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(make_bed(), 10.0, speech_ref_rms=3000.0)
        a = stage.transform(silence)
        b = stage.transform(silence)
        stage.reset()
        whole = stage.transform(silence + silence)
        assert a + b == whole

    def test_bed_loops_seamlessly_past_its_end(self):
        bed = make_bed(n_samples=CHUNK_SAMPLES + CHUNK_SAMPLES // 2)  # 1.5 chunks
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(bed, 10.0, speech_ref_rms=3000.0)
        out2 = stage.transform(silence) + stage.transform(silence)  # wraps once
        # second wrap-around pass must replay the same bed samples
        stage.reset()
        expected_first = stage.transform(silence)
        assert out2[len(bed) : len(bed) + 100] == expected_first[:100]

    def test_constant_bed_level_through_silence(self):
        # §11.2: fixed-reference SNR keeps the bed at one level whether the
        # user is speaking or silent — no noise-floor pumping.
        speech_chunk = speech_shaped(0.02, target_rms=3000.0)
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(make_bed(), 10.0, speech_ref_rms=3000.0)
        expected_bed_rms = 3000.0 / (10.0 ** (10.0 / 20.0))
        stage.transform(speech_chunk)
        for _ in range(5):  # bed level in pure-silence chunks == target level
            assert rms(stage.transform(silence)) == pytest.approx(expected_bed_rms, rel=0.25)

    def test_default_reference_is_minus_20_dbfs(self):
        assert SPEECH_REF_RMS_DEFAULT == pytest.approx(3276.8)
        silence = b"\x00\x00" * RATE
        stage = NoiseStage(make_bed(), 20.0)  # no explicit ref
        assert rms(stage.transform(silence)) == pytest.approx(3276.8 / 10.0, rel=0.05)

    def test_reset_rewinds_bed(self):
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(make_bed(), 10.0, speech_ref_rms=3000.0)
        first = stage.transform(silence)
        stage.transform(silence)
        stage.reset()
        assert stage.transform(silence) == first

    def test_mixing_clips_not_wraps(self):
        loud = (np.full(CHUNK_SAMPLES, 30_000)).astype(np.int16).tobytes()
        stage = NoiseStage(make_bed(amp=12_000), 0.0, speech_ref_rms=12_000.0)
        out = np.frombuffer(stage.transform(loud), dtype=np.int16)
        assert out.max() <= 32767 and out.min() >= -32768
        assert out.max() == 32767  # clipping did occur (would wrap if unsafe)

    def test_rejects_empty_or_silent_bed(self):
        with pytest.raises(ValueError, match="empty"):
            NoiseStage(b"", 10.0)
        with pytest.raises(ValueError, match="silence"):
            NoiseStage(b"\x00\x00" * 100, 10.0)


class TestLoadBed:
    def test_load_16k_roundtrip(self, tmp_path: Path):
        pcm = make_bed()
        assert load_bed(write_wav(tmp_path / "b.wav", pcm)) == pcm

    def test_load_resamples_to_16k(self, tmp_path: Path):
        pcm = make_bed(n_samples=32_000)
        out = load_bed(write_wav(tmp_path / "b32.wav", pcm, rate=32_000))
        assert len(out) == len(pcm) // 2  # 32 kHz → 16 kHz halves the samples

    def test_load_rejects_stereo(self, tmp_path: Path):
        path = write_wav(tmp_path / "st.wav", make_bed(), channels=2)
        with pytest.raises(ValueError, match="mono"):
            load_bed(path)

    def test_resolve_bed_path_prefers_explicit_path_then_bed_dir(self, tmp_path: Path):
        explicit = write_wav(tmp_path / "mybed.wav", make_bed())
        assert resolve_bed_path(str(explicit)) == explicit
        named = write_wav(tmp_path / "cafe.wav", make_bed())
        assert resolve_bed_path("cafe", bed_dir=tmp_path) == named


# ------------------------------------------------------------------- μ-law


class TestMuLaw:
    # Known G.711/audioop vectors (verified bit-exact against CPython
    # audioop over the full int16 domain during development).
    ENCODE_VECTORS = [
        (0, 0xFF),
        (1, 0xFF),
        (-1, 0x7E),
        (100, 0xF2),
        (-100, 0x72),
        (1000, 0xCE),
        (-1000, 0x4E),
        (8192, 0x9F),
        (-8192, 0x1F),
        (32635, 0x80),
        (32767, 0x80),
        (-32768, 0x00),
    ]
    DECODE_VECTORS = [
        (0x00, -32124),
        (0x7F, 0),
        (0x80, 32124),
        (0xFF, 0),
        (0x9A, 10876),
        (0x1A, -10876),
        (0xF0, 120),
        (0x70, -120),
    ]

    def test_encode_known_vectors(self):
        lin = np.array([v for v, _ in self.ENCODE_VECTORS], dtype=np.int16)
        expected = np.array([c for _, c in self.ENCODE_VECTORS], dtype=np.uint8)
        assert np.array_equal(mulaw_encode(lin), expected)

    def test_decode_known_vectors(self):
        codes = np.array([c for c, _ in self.DECODE_VECTORS], dtype=np.uint8)
        expected = np.array([v for _, v in self.DECODE_VECTORS], dtype=np.int16)
        assert np.array_equal(mulaw_decode(codes), expected)

    def test_encode_decode_roundtrip_error_bounded(self):
        # μ-law is 8-bit log-companded: round trip error per sample is
        # bounded by the segment quantization step (≤ 1024 at full scale).
        x = np.linspace(-32000, 32000, 4001).astype(np.int16)
        back = mulaw_decode(mulaw_encode(x)).astype(np.int32)
        assert np.max(np.abs(back - x.astype(np.int32))) <= 1024

    def test_stage_preserves_length(self):
        for n in (320, 640, 4000, 16_000):
            pcm = speech_shaped(n / RATE, target_rms=3000.0)
            out = MuLawStage().transform(pcm)
            assert abs(len(out) - len(pcm)) <= 2  # ±1 sample

    def test_stage_preserves_audible_band_energy(self):
        # 440 Hz survives 8 kHz telephony untouched (well under 4 kHz Nyquist).
        t = np.arange(RATE) / RATE
        pcm = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16).tobytes()
        out = MuLawStage().transform(pcm)
        assert rms(out) == pytest.approx(rms(pcm), rel=0.05)

    def test_stage_removes_above_4k(self):
        # 6 kHz cannot survive the 8 kHz round trip: it is the line, not EQ.
        t = np.arange(RATE) / RATE
        pcm = (np.sin(2 * np.pi * 6000 * t) * 8000).astype(np.int16).tobytes()
        assert rms(MuLawStage().transform(pcm)) < 0.1 * rms(pcm)

    def test_empty_chunk_passthrough(self):
        assert MuLawStage().transform(b"") == b""


# ------------------------------------------------------------------- drops


class TestDropStage:
    def test_seeded_determinism(self):
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(50)]
        s1, s2 = DropStage(20.0, seed=9), DropStage(20.0, seed=9)
        assert [s1.transform(c) for c in chunks] == [s2.transform(c) for c in chunks]

    def test_different_seed_different_drops(self):
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(200)]
        s1, s2 = DropStage(20.0, seed=1), DropStage(20.0, seed=2)
        assert [s1.transform(c) for c in chunks] != [s2.transform(c) for c in chunks]

    def test_drop_rate_approximates_target(self):
        chunk = make_bed(CHUNK_SAMPLES)
        silence = b"\x00" * len(chunk)
        stage = DropStage(10.0, seed=123)
        dropped = sum(stage.transform(chunk) == silence for _ in range(1000))
        assert 60 <= dropped <= 140  # 10% of 1000, binomial ±4σ

    def test_dropped_chunks_are_exact_silence_same_length(self):
        chunk = make_bed(CHUNK_SAMPLES)
        stage = DropStage(100.0, seed=0)
        out = stage.transform(chunk)
        assert out == b"\x00" * len(chunk)

    def test_reset_replays_same_sequence(self):
        chunk = make_bed(CHUNK_SAMPLES)
        stage = DropStage(30.0, seed=4)
        first = [stage.transform(chunk) for _ in range(100)]
        stage.reset()
        assert [stage.transform(chunk) for _ in range(100)] == first

    def test_zero_pct_never_drops(self):
        chunk = make_bed(CHUNK_SAMPLES)
        stage = DropStage(0.0, seed=0)
        assert all(stage.transform(chunk) == chunk for _ in range(200))


# ------------------------------------------------------------------- jitter


class TestJitterStage:
    def _chunks(self, n: int = 400) -> list[bytes]:
        return [i.to_bytes(2, "little") * CHUNK_SAMPLES for i in range(n)]

    def test_chunk_count_conserved(self):
        stage = JitterStage(40.0, seed=5)
        outs = [stage.transform(c) for c in self._chunks()]
        assert len(outs) == 400  # one output (possibly empty) per input

    def test_bytes_conserved_order_preserved(self):
        # Store-and-forward: total byte stream is identical (a held chunk is
        # only *delayed* into the next emission, never reordered/lost); at
        # most one trailing chunk remains buffered in the stage.
        stage = JitterStage(60.0, seed=5)
        ins = self._chunks()
        outs = [stage.transform(c) for c in ins]
        emitted = b"".join(outs)
        full = b"".join(ins)
        assert full.startswith(emitted)
        assert len(full) - len(emitted) <= len(ins[0])  # ≤ one held chunk
        assert any(o == b"" for o in outs)  # jitter actually happened
        assert any(len(o) == 2 * len(ins[0]) for o in outs)  # held+next emission

    def test_seeded_determinism(self):
        ins = self._chunks(200)
        s1, s2 = JitterStage(40.0, seed=8), JitterStage(40.0, seed=8)
        assert [s1.transform(c) for c in ins] == [s2.transform(c) for c in ins]

    def test_reset_clears_held_chunk_and_reseeds(self):
        stage = JitterStage(60.0, seed=5)
        ins = self._chunks(100)
        first = [stage.transform(c) for c in ins]
        stage.reset()
        assert [stage.transform(c) for c in ins] == first

    def test_zero_jitter_is_identity(self):
        stage = JitterStage(0.0, seed=1)
        ins = self._chunks(100)
        assert [stage.transform(c) for c in ins] == ins


# ------------------------------------------------------------- chain builder


class TestChainAndDirectives:
    def test_each_axis_maps_to_its_stage_in_order(self, tmp_path: Path):
        bed = write_wav(tmp_path / "cafe.wav", make_bed())
        spec = PerturbationSpec(
            id="combo",
            noise=NoiseSpec(bed="cafe", snr_db=5.0),
            degradation=DegradationSpec(mulaw_8k=True, drop_pct=1.0, jitter_ms=20.0),
            seed=99,
        )
        chain, directives = chain_and_directives(spec, bed_dir=tmp_path, scene=False)
        assert [type(s) for s in chain.stages] == [NoiseStage, MuLawStage, DropStage, JitterStage]
        assert chain.stages[0].snr_db == 5.0
        assert chain.stages[2].drop_pct == 1.0
        assert chain.stages[3].max_jitter_ms == 20.0
        assert directives == type(directives)()  # no directive axes set
        assert bed.exists()

    def test_partial_degradation_only_builds_requested_stages(self):
        spec = PerturbationSpec(id="drops-only", degradation=DegradationSpec(drop_pct=2.0))
        chain, _ = chain_and_directives(spec, scene=False)
        assert [type(s) for s in chain.stages] == [DropStage]

    def test_spec_seed_feeds_stochastic_stages(self, tmp_path: Path):
        spec_a = PerturbationSpec(
            id="s", degradation=DegradationSpec(drop_pct=50.0, jitter_ms=40.0), seed=7
        )
        spec_b = spec_a.model_copy(update={"seed": 8})
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(100)]
        chain_a = chain_and_directives(spec_a)[0]
        chain_a2 = chain_and_directives(spec_a)[0]
        chain_b = chain_and_directives(spec_b)[0]
        out_a = [chain_a.transform(c) for c in chunks]
        out_a2 = [chain_a2.transform(c) for c in chunks]
        out_b = [chain_b.transform(c) for c in chunks]
        assert out_a == out_a2
        assert out_a != out_b

    def test_directive_axes_populated(self):
        spec = PerturbationSpec(
            id="dir",
            accent="en-accent-fr",
            behavior="impatient",
            barge_in=BargeInSpec(prob=0.5, min_frac=0.2, max_frac=0.9),
        )
        chain, d = chain_and_directives(spec, scene=False)
        assert chain.stages == []
        assert d.accent_profile == "en-accent-fr"
        assert d.persona_override == "impatient"
        assert d.barge_in == spec.barge_in

    def test_none_spec_identity(self):
        chain, d = chain_and_directives(None, scene=False)
        assert chain.stages == [] and d.accent_profile is None and d.barge_in is None
