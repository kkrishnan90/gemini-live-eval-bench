"""Phase-11 perturbation stages: noise, μ-law, drops, jitter, chain mapping.

v0.10 additions covered here: C2/F2 dynamic event beds, G1 volume
fluctuation stage + wiring, and the schema-flag plumbing behind them.
"""

from __future__ import annotations

import hashlib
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
    VolumeFluctuationStage,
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


# ------------------------------------------------------------------- bed phase


class TestBedPhase:
    """Per-trial bed phase via start_offset_samples (builder seeds spec.seed)."""

    def test_stage_starts_at_offset(self):
        bed = make_bed(RATE)
        stage = NoiseStage(bed, 10.0, speech_ref_rms=3000.0, start_offset_samples=1000)
        advanced = NoiseStage(bed, 10.0, speech_ref_rms=3000.0)
        advanced.transform(b"\x00\x00" * 1000)  # walk to the same position
        silence = b"\x00\x00" * CHUNK_SAMPLES
        assert stage.transform(silence) == advanced.transform(silence)

    def test_reset_rewinds_to_offset_not_zero(self):
        bed = make_bed(RATE)
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(bed, 10.0, speech_ref_rms=3000.0, start_offset_samples=1000)
        first = stage.transform(silence)
        stage.transform(silence)
        stage.reset()
        assert stage.transform(silence) == first

    def test_offset_wraps_past_bed_end(self):
        bed = make_bed(CHUNK_SAMPLES + CHUNK_SAMPLES // 2)  # 1.5 chunks
        silence = b"\x00\x00" * CHUNK_SAMPLES
        stage = NoiseStage(bed, 10.0, speech_ref_rms=3000.0, start_offset_samples=CHUNK_SAMPLES)
        out = stage.transform(silence) + stage.transform(silence)
        fresh = NoiseStage(bed, 10.0, speech_ref_rms=3000.0)
        from_zero = fresh.transform(silence)  # bed replayed from sample 0
        # first chunk emits bed[offset:] then wraps to bed[0:]; the wrapped
        # region starts at byte 2 * (bed_samples - offset)
        wrap_byte = 2 * (CHUNK_SAMPLES + CHUNK_SAMPLES // 2 - CHUNK_SAMPLES)
        assert out[wrap_byte : wrap_byte + 100] == from_zero[:100]

    def test_builder_seeds_phase_from_spec_seed(self, tmp_path: Path):
        write_wav(tmp_path / "cafe.wav", make_bed(RATE))
        mk = lambda seed: PerturbationSpec(  # noqa: E731
            id="p", noise=NoiseSpec(bed="cafe", snr_db=10.0), seed=seed
        )
        chain_a, _ = chain_and_directives(mk(42), bed_dir=tmp_path, scene=False)
        chain_a2, _ = chain_and_directives(mk(42), bed_dir=tmp_path, scene=False)
        chain_b, _ = chain_and_directives(mk(43), bed_dir=tmp_path, scene=False)
        noise_a, noise_a2, noise_b = (
            chain_a.stages[0],
            chain_a2.stages[0],
            chain_b.stages[0],
        )
        assert type(noise_a) is NoiseStage
        assert noise_a._start == noise_a2._start  # same seed → same phase
        assert noise_a._start % 2 == 0  # even-sample aligned
        assert noise_a._start != noise_b._start  # different seed → different phase
        silence = b"\x00\x00" * CHUNK_SAMPLES
        assert chain_a.transform(silence) == chain_a2.transform(silence)
        assert chain_a.transform(silence) != chain_b.transform(silence)

    def test_builder_without_seed_keeps_zero_phase(self, tmp_path: Path):
        write_wav(tmp_path / "cafe.wav", make_bed(RATE))
        spec = PerturbationSpec(id="noseed", noise=NoiseSpec(bed="cafe", snr_db=10.0))
        chain, _ = chain_and_directives(spec, bed_dir=tmp_path, scene=False)
        assert chain.stages[0]._start == 0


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
        stage = DropStage(10.0, seed=123)
        dropped = sum(stage.transform(chunk) != chunk for _ in range(1000))
        assert 60 <= dropped <= 140  # 10% of 1000, binomial ±4σ

    def test_first_ever_drop_stays_zeros_same_length(self):
        chunk = make_bed(CHUNK_SAMPLES, seed=5)
        stage = DropStage(100.0, seed=0)
        out = stage.transform(chunk)
        assert len(out) == len(chunk)
        assert out == b"\x00" * len(chunk)

    def test_plc_repeats_previous_chunk_halved_per_consecutive_drop(self):
        # seed 197 @ 30%: draw pattern is survive, drop, drop, drop, drop, …
        good = make_bed(CHUNK_SAMPLES, seed=1)
        stage = DropStage(30.0, seed=197)
        assert stage.transform(good) == good  # good chunk seeds PLC history
        ref = np.frombuffer(good, np.int16).astype(np.float64)
        d1 = np.frombuffer(stage.transform(good), np.int16).astype(np.float64)
        d2 = np.frombuffer(stage.transform(good), np.int16).astype(np.float64)
        d3 = np.frombuffer(stage.transform(good), np.int16).astype(np.float64)
        assert len(d1) == len(ref)
        assert d1 == pytest.approx(ref * 0.5, abs=1.0)
        assert d2 == pytest.approx(ref * 0.25, abs=1.0)
        assert d3 == pytest.approx(ref * 0.125, abs=1.0)

    def test_plc_decay_resets_after_a_good_chunk(self):
        # seed 197 @ 30%: survive, four consecutive drops, then survive again
        good = make_bed(CHUNK_SAMPLES, seed=2)
        stage = DropStage(30.0, seed=197)
        assert stage.transform(good) == good
        for _ in range(4):  # consecutive drops at 50%, 25%, 12.5%, 6.25%
            assert stage.transform(good) != good
        assert stage.transform(good) == good  # concealment restarted at unity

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


# ------------------------------------------------- dynamic event beds (C2/F2)


def _bursty_bed(seconds: float = 30.0, seed: int = 21) -> bytes:
    """Chatter-like low bed with planted high-crest impulsive bursts."""
    rng = np.random.default_rng(seed)
    n = int(RATE * seconds)
    bed = rng.standard_normal(n) * 500.0
    ln = int(0.25 * RATE)
    t = np.arange(ln) / RATE
    clap = np.sin(2 * np.pi * 900 * t) * np.exp(-t / 0.04) * 30_000.0
    for center in (2.0, 7.5, 13.0, 19.5, 26.0):
        start = int(center * RATE)
        if start + ln <= n:
            bed[start : start + ln] += clap
    return np.clip(bed, -32768, 32767).astype(np.int16).tobytes()


class TestDynamicBed:
    SILENCE = b"\x00\x00" * CHUNK_SAMPLES

    def _stage(self, bed_pcm: bytes, seed: int = 5, ref: float = 3000.0) -> NoiseStage:
        return NoiseStage(bed_pcm, 10.0, speech_ref_rms=ref, dynamic_events=True, seed=seed)

    def _stream_hash(self, stage: NoiseStage, n_chunks: int = 400) -> str:
        digest = hashlib.sha256()
        for _ in range(n_chunks):
            digest.update(stage.transform(self.SILENCE))
        return digest.hexdigest()

    def test_base_is_at_least_eight_minutes(self):
        assert self._stage(_bursty_bed()).base_duration_s >= 480.0

    def test_same_seed_produces_identical_output_hash(self):
        bed = _bursty_bed()
        assert self._stream_hash(self._stage(bed)) == self._stream_hash(self._stage(bed))

    def test_different_seed_changes_the_scene(self):
        bed = _bursty_bed()
        assert self._stream_hash(self._stage(bed, seed=5)) != self._stream_hash(
            self._stage(bed, seed=6)
        )

    def test_reset_rewinds_base_and_event_timeline(self):
        stage = self._stage(_bursty_bed())
        first = self._stream_hash(stage)
        stage.reset()
        assert self._stream_hash(stage) == first

    def test_events_are_scheduled_poisson_style_across_the_trial(self):
        events = self._stage(_bursty_bed()).scheduled_events
        assert len(events) >= 5  # mean interval 25 s over ~8 min ⇒ expect ~19
        starts = [start for start, _ in events]
        assert starts == sorted(starts)
        assert all(0 <= start < 480 * RATE for start in starts)

    def test_event_peaks_land_within_6db_of_speech_reference_f2(self):
        ref = 3000.0
        peaks = [peak for _, peak in self._stage(_bursty_bed(), ref=ref).scheduled_events]
        assert peaks
        for peak in peaks:
            assert 20.0 * np.log10(peak / ref) == pytest.approx(0.0, abs=6.5)

    def test_static_path_unchanged_when_flag_false(self):
        bed = make_bed(RATE * 4, seed=9)
        legacy = NoiseStage(bed, 10.0, speech_ref_rms=3000.0)
        off = NoiseStage(bed, 10.0, speech_ref_rms=3000.0, dynamic_events=False, seed=99)
        stream = [self.SILENCE] * 20
        assert [legacy.transform(c) for c in stream] == [off.transform(c) for c in stream]
        assert off.scheduled_events == []

    def test_builder_wires_dynamic_flag_from_spec(self, tmp_path: Path):
        write_wav(tmp_path / "cafe.wav", _bursty_bed(12))
        spec = PerturbationSpec(
            id="dyn",
            noise=NoiseSpec(bed="cafe", snr_db=8.0, dynamic_events=True),
            seed=3,
        )
        chain, _ = chain_and_directives(spec, bed_dir=tmp_path, scene=False)
        assert isinstance(chain.stages[0], NoiseStage)
        assert chain.stages[0].scheduled_events

    def test_full_dynamic_chain_is_replay_deterministic(self, tmp_path: Path):
        write_wav(tmp_path / "cafe.wav", _bursty_bed(12))
        spec = PerturbationSpec(
            id="full",
            noise=NoiseSpec(bed="cafe", snr_db=6.0, dynamic_events=True),
            degradation=DegradationSpec(
                mulaw_8k=True, drop_pct=0.5, jitter_ms=20.0, volume_fluctuation=True
            ),
            seed=77,
        )
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(150)]
        chain_a, _ = chain_and_directives(spec, bed_dir=tmp_path)
        chain_b, _ = chain_and_directives(spec, bed_dir=tmp_path)
        out_a = [chain_a.transform(c) for c in chunks]
        assert out_a == [chain_b.transform(c) for c in chunks]
        chain_a.reset()
        assert [chain_a.transform(c) for c in chunks] == out_a


# --------------------------------------------------- volume fluctuation (G1)


def _tone_chunk(freq_hz: float = 1000.0, amp: float = 8000.0) -> bytes:
    # 20 ms at 16 kHz is exactly 20 cycles of a 1 kHz sine → clean RMS reads.
    t = np.arange(CHUNK_SAMPLES) / RATE
    return (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16).tobytes()


class TestVolumeFluctuationStage:
    def test_gain_wanders_slowly_within_pm3db(self):
        stage = VolumeFluctuationStage(seed=11)
        tone = _tone_chunk()
        in_rms = rms(tone)
        gains = []
        for _ in range(1500):  # 30 s of chunks
            gains.append(20.0 * np.log10(rms(stage.transform(tone)) / in_rms))
        assert all(-3.05 <= g <= 3.05 for g in gains)
        assert max(gains) - min(gains) > 1.0  # it actually wanders

    def test_seeded_determinism_and_seed_sensitivity(self):
        tone = _tone_chunk()

        def run(seed: int) -> list[bytes]:
            stage = VolumeFluctuationStage(seed)
            return [stage.transform(tone) for _ in range(300)]

        assert run(7) == run(7)
        assert run(7) != run(8)

    def test_chunked_equals_one_shot(self):
        pcm = b"".join(_tone_chunk() for _ in range(30))
        whole = VolumeFluctuationStage(seed=4).transform(pcm)
        staged = VolumeFluctuationStage(seed=4)
        parts = b"".join(staged.transform(_tone_chunk()) for _ in range(30))
        assert whole == parts

    def test_clips_instead_of_wrapping_at_hot_levels(self):
        stage = VolumeFluctuationStage(seed=2)
        hot = (np.full(CHUNK_SAMPLES, 30_000)).astype(np.int16).tobytes()
        for _ in range(500):
            out = np.frombuffer(stage.transform(hot), dtype=np.int16)
            assert out.max() <= 32767 and out.min() >= -32768

    def test_reset_replays_same_trajectory(self):
        tone = _tone_chunk()
        stage = VolumeFluctuationStage(seed=13)
        first = [stage.transform(tone) for _ in range(200)]
        stage.reset()
        assert [stage.transform(tone) for _ in range(200)] == first


class TestVolumeFluctuationWiring:
    DEG: dict = {"mulaw_8k": True, "drop_pct": 1.0, "jitter_ms": 20.0}

    def test_flag_appends_stage_last_on_the_line(self):
        spec = PerturbationSpec(
            id="vf",
            degradation=DegradationSpec(**self.DEG, volume_fluctuation=True),
            seed=5,
        )
        chain, _ = chain_and_directives(spec, scene=False)
        assert [type(s) for s in chain.stages] == [
            MuLawStage,
            DropStage,
            JitterStage,
            VolumeFluctuationStage,
        ]

    def test_default_off_keeps_legacy_chain_and_bytes(self):
        legacy = PerturbationSpec(id="v", degradation=DegradationSpec(**self.DEG), seed=42)
        explicit_off = PerturbationSpec(
            id="v",
            degradation=DegradationSpec(**self.DEG, volume_fluctuation=False),
            seed=42,
        )
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(100)]
        chain_l = chain_and_directives(legacy, scene=False)[0]
        chain_e = chain_and_directives(explicit_off, scene=False)[0]
        assert [type(s) for s in chain_e.stages] == [type(s) for s in chain_l.stages]
        assert [chain_l.transform(c) for c in chunks] == [chain_e.transform(c) for c in chunks]

    def test_volume_fluctuation_replay_deterministic_per_spec_seed(self):
        chunks = [make_bed(CHUNK_SAMPLES, seed=i) for i in range(100)]

        def spec(seed: int) -> PerturbationSpec:
            return PerturbationSpec(
                id=f"vf-{seed}",
                degradation=DegradationSpec(jitter_ms=20.0, volume_fluctuation=True),
                seed=seed,
            )

        chain_a, _ = chain_and_directives(spec(9), scene=False)
        chain_a2, _ = chain_and_directives(spec(9), scene=False)
        chain_b, _ = chain_and_directives(spec(10), scene=False)
        out_a = [chain_a.transform(c) for c in chunks]
        assert out_a == [chain_a2.transform(c) for c in chunks]
        assert out_a != [chain_b.transform(c) for c in chunks]
