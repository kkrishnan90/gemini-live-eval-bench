"""Tests for the perturbation chain plumbing and reference stages."""

import numpy as np
import pytest
from audiobus.perturb import (
    AgcStage,
    DropStage,
    GainStage,
    JitterStage,
    MicChannelStage,
    MuLawStage,
    NoiseFloorTracker,
    NoiseStage,
    NoopStage,
    PerturbationChain,
    RoomStage,
    build_chain,
    chain_and_directives,
)
from eval_schemas import BargeInSpec, DegradationSpec, NoiseSpec, PerturbationSpec

RATE = 16_000
CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz


def _sine_pcm(amplitude: float, n: int = 320) -> bytes:
    t = np.arange(n) / RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16).tobytes()


class CountingStage:
    """Records transform/reset activity for chain-behavior tests."""

    def __init__(self) -> None:
        self.transforms = 0
        self.resets = 0

    def transform(self, chunk: bytes) -> bytes:
        self.transforms += 1
        return chunk

    def reset(self) -> None:
        self.resets += 1


def test_empty_chain_is_identity():
    chunk = _sine_pcm(10_000)
    assert PerturbationChain().transform(chunk) == chunk


def test_noop_stage_is_identity():
    chunk = _sine_pcm(10_000)
    assert PerturbationChain([NoopStage()]).transform(chunk) == chunk


def test_gain_stage_scales():
    chunk = _sine_pcm(10_000)
    out = GainStage(-6.0206).transform(chunk)  # -6.02 dB ~= x0.5
    peak_in = np.abs(np.frombuffer(chunk, dtype=np.int16)).max()
    peak_out = np.abs(np.frombuffer(out, dtype=np.int16)).max()
    assert peak_out == pytest.approx(peak_in * 0.5, rel=0.01)


def test_gain_stage_clips_instead_of_wrapping():
    chunk = _sine_pcm(30_000)
    out = np.frombuffer(GainStage(+12.0).transform(chunk), dtype=np.int16)
    assert out.max() == 32767
    assert out.min() == -32768


def test_stage_order_matters():
    # +12 dB clips full-scale-ish audio; the subsequent -12 dB cannot undo
    # the clipping. In the reverse order the round trip is nearly lossless.
    chunk = _sine_pcm(20_000)
    boosted_first = PerturbationChain([GainStage(+12.0), GainStage(-12.0)]).transform(chunk)
    cut_first = PerturbationChain([GainStage(-12.0), GainStage(+12.0)]).transform(chunk)
    peak_boosted = np.abs(np.frombuffer(boosted_first, dtype=np.int16)).max()
    peak_cut = np.abs(np.frombuffer(cut_first, dtype=np.int16)).max()
    assert peak_boosted < 10_000  # clipped at 32767, then quartered
    assert peak_cut == pytest.approx(20_000, rel=0.02)


def test_reset_hits_every_stage():
    stages = [CountingStage(), CountingStage(), CountingStage()]
    chain = PerturbationChain(stages)
    chain.transform(b"\x00\x00")
    chain.reset()
    chain.reset()
    assert [s.transforms for s in stages] == [1, 1, 1]
    assert [s.resets for s in stages] == [2, 2, 2]


def test_build_chain_none_is_identity():
    chain = build_chain(None, scene=False)
    chunk = _sine_pcm(5_000)
    assert chain.transform(chunk) == chunk
    assert chain.stages == []


def test_build_chain_all_empty_spec_is_identity():
    chain = build_chain(PerturbationSpec(id="clean"), scene=False)
    assert chain.stages == []


def _bed_wav(tmp_path, n_samples: int = 16_000) -> str:
    """Write a small deterministic 16 kHz noise-bed WAV; return its path."""
    import wave

    rng = np.random.default_rng(7)
    pcm = (rng.standard_normal(n_samples) * 3000).astype(np.int16)
    path = tmp_path / "bed.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(pcm.tobytes())
    return str(path)


def test_build_chain_populated_spec_builds_stages(tmp_path):
    # Phase 11 replaced the Phase-1 NotImplementedError guard: a fully
    # populated spec now yields the ordered chain (noise BEFORE degradation,
    # per the §11 diagram) and no longer raises.
    spec = PerturbationSpec(
        id="everything",
        accent="en-accent-fr",
        noise=NoiseSpec(bed=_bed_wav(tmp_path), snr_db=10.0),
        degradation=DegradationSpec(mulaw_8k=True, drop_pct=1.0, jitter_ms=40.0),
        behavior="impatient",
        barge_in=BargeInSpec(prob=0.3, min_frac=0.3, max_frac=0.7),
        seed=42,
    )
    chain = build_chain(spec, scene=False)
    assert [type(s) for s in chain.stages] == [NoiseStage, MuLawStage, DropStage, JitterStage]


def test_directive_only_spec_yields_empty_chain():
    # accent/behavior/barge_in are worker directives, not audio stages —
    # populated, they must neither raise nor add chain stages.
    spec = PerturbationSpec(
        id="directives-only",
        accent="en-accent-in",
        behavior="chatty",
        barge_in=BargeInSpec(prob=1.0),
    )
    chain, directives = chain_and_directives(spec, scene=False)
    assert chain.stages == []
    assert directives.accent_profile == "en-accent-in"
    assert directives.persona_override == "chatty"
    assert directives.barge_in is not None and directives.barge_in.prob == 1.0


def test_build_chain_missing_bed_raises(tmp_path):
    spec = PerturbationSpec(id="nobed", noise=NoiseSpec(bed="no-such-bed", snr_db=10.0))
    with pytest.raises(FileNotFoundError, match="no-such-bed"):
        build_chain(spec, bed_dir=tmp_path)


# ---------------------------------------------------------- capture scene tests


def test_scene_chain_built_even_without_spec():
    chain, _ = chain_and_directives(None)
    names = [type(s).__name__ for s in chain.stages]
    assert names == ["RoomStage", "AgcStage", "MicChannelStage"]
    chain_off, _ = chain_and_directives(None, scene=False)
    assert chain_off.stages == []


def test_scene_order_room_noise_agc_mic_then_degradation(tmp_path):
    # C3 fix: the single-channel AGC sits AFTER the noise bed (a phone's AGC
    # sees only the whole mix); room reflections apply to the voice first.
    spec = PerturbationSpec(
        id="order",
        noise=NoiseSpec(bed=_bed_wav(tmp_path), snr_db=10.0),
        degradation=DegradationSpec(mulaw_8k=True, drop_pct=1.0, jitter_ms=20.0),
    )
    chain, _ = chain_and_directives(spec)
    names = [type(s).__name__ for s in chain.stages]
    assert names == [
        "RoomStage",
        "NoiseStage",
        "AgcStage",
        "MicChannelStage",
        "MuLawStage",
        "DropStage",
        "JitterStage",
    ]


class TestNoiseFloorTracker:
    def test_falls_instantly_onto_quieter_chunks(self):
        tracker = NoiseFloorTracker()
        tracker.observe(1000.0, CHUNK_SAMPLES)
        assert tracker.floor_rms == 1000.0
        tracker.observe(5000.0, CHUNK_SAMPLES)
        assert tracker.floor_rms < 1100.0  # slow release, not tracking
        tracker.observe(500.0, CHUNK_SAMPLES)
        assert tracker.floor_rms == 500.0  # instant min-tracking attack

    def test_release_time_constant_is_about_two_seconds(self):
        tracker = NoiseFloorTracker()
        tracker.observe(100.0, CHUNK_SAMPLES)
        for _ in range(100):  # 2 s of sustained loud chunks at 20 ms
            tracker.observe(10_000.0, CHUNK_SAMPLES)
        # exponential approach: ~63% of the span after one time constant
        assert 6000.0 < tracker.floor_rms < 6800.0

    def test_gate_sits_6db_above_floor(self):
        tracker = NoiseFloorTracker()
        tracker.observe(1000.0, CHUNK_SAMPLES)
        assert tracker.gate_rms() == pytest.approx(1000.0 * 10 ** (6 / 20))

    def test_reset_unprimes(self):
        tracker = NoiseFloorTracker()
        tracker.observe(1000.0, CHUNK_SAMPLES)
        tracker.reset()
        assert tracker.floor_rms == 0.0
        tracker.observe(800.0, CHUNK_SAMPLES)
        assert tracker.floor_rms == 800.0  # re-primes from scratch


def test_agc_converges_hot_voice_to_target():
    stage = AgcStage()
    ambience = (np.full(CHUNK_SAMPLES, 200, dtype=np.int16)).tobytes()  # floor level
    hot = (np.full(CHUNK_SAMPLES, int(32768 * 10 ** (-8 / 20)), dtype=np.int16)).tobytes()
    for _ in range(20):  # prime the floor low so speech clears the gate
        stage.transform(ambience)
    out = hot
    for _ in range(40):  # 0.8 s of chunks: enough for the −12 dB pull-down
        out = stage.transform(hot)
    rms = np.sqrt(np.mean(np.frombuffer(out, np.int16).astype(np.float64) ** 2))
    target = 32768 * 10 ** (-20 / 20)
    assert rms == pytest.approx(target, rel=0.15)


def test_agc_adapts_only_above_floor_gate():
    stage = AgcStage()
    bed_like = (np.full(CHUNK_SAMPLES, 3000, dtype=np.int16)).tobytes()
    for _ in range(60):  # constant bed-level stream: floor tracks it
        stage.transform(bed_like)
    assert stage.gain_db == 0.0  # gate never opened → gain never moved


def test_agc_freezes_gain_through_noise_only_chunks():
    stage = AgcStage()
    quiet = (np.full(CHUNK_SAMPLES, 200, dtype=np.int16)).tobytes()
    hot = (np.full(CHUNK_SAMPLES, 12_000, dtype=np.int16)).tobytes()
    for _ in range(10):
        stage.transform(quiet)
    g_before = stage.gain_db
    for _ in range(30):
        stage.transform(hot)
    g_adapted = stage.gain_db
    assert g_adapted < g_before  # speech cleared the gate → adapted down
    for _ in range(40):
        stage.transform(quiet)  # bed-only chunks: floor snaps down, gate shuts
    assert stage.gain_db == g_adapted


def test_agc_reset_restores_initial_state():
    hot = (np.full(CHUNK_SAMPLES, int(32768 * 10 ** (-8 / 20)), dtype=np.int16)).tobytes()
    quiet = (np.full(CHUNK_SAMPLES, 200, dtype=np.int16)).tobytes()
    stage = AgcStage()
    for _ in range(30):
        stage.transform(quiet)
        stage.transform(hot)
    stage.reset()
    assert stage.gain_db == 0.0
    fresh = AgcStage()
    stream = [hot] * 5 + [quiet] * 5
    assert [stage.transform(c) for c in stream] == [fresh.transform(c) for c in stream]


def test_mic_channel_kills_digital_black():
    stage = MicChannelStage(seed=3)
    out = np.frombuffer(stage.transform(b"\x00" * 640), np.int16).astype(np.float64)
    assert 0.0 < np.sqrt(np.mean(out**2)) < 60.0  # faint floor, ~−60 dBFS


def test_mic_channel_comfort_floor_is_room_tone_at_minus_60_dbfs():
    stage = MicChannelStage(seed=3)
    outs = [stage.transform(b"\x00" * 640) for _ in range(50)]
    arr = np.concatenate([np.frombuffer(o, np.int16) for o in outs[10:]]).astype(np.float64)
    dbfs = 20.0 * np.log10(np.sqrt(np.mean(arr**2)) / 32768.0)
    assert abs(dbfs - (-60.0)) <= 1.5


def test_mic_channel_comfort_floor_seeded_deterministic():
    chunk = b"\x00" * 1280

    def run(seed: int) -> bytes:
        stage = MicChannelStage(seed=seed)
        return b"".join(stage.transform(chunk) for _ in range(20))

    assert run(7) == run(7)
    assert run(7) != run(8)


def _steady_band_ratio(band: str, freq: float) -> float:
    """Output/input RMS ratio of MicChannelStage(band) for a steady sine."""
    stage = MicChannelStage(seed=0, band=band)
    n = 1600  # whole cycles at all tested freqs → continuous across calls
    t = np.arange(n) / RATE
    pcm = (8000.0 * np.sin(2 * np.pi * freq * t)).astype(np.int16).tobytes()
    stage.transform(pcm)  # flush the startup transient
    out = np.frombuffer(stage.transform(pcm), dtype=np.int16).astype(np.float64)
    in_rms = 8000.0 / np.sqrt(2.0)
    return float(np.sqrt(np.mean(out**2))) / in_rms


class TestMicChannelBand:
    def test_telephony_passband_edges_near_minus_3db(self):
        # 4th-order Butterworth corners: 300 Hz and 3400 Hz sit at ≈ −3 dB
        for freq in (300.0, 3400.0):
            ratio_db = 20.0 * np.log10(_steady_band_ratio("telephony", freq))
            assert ratio_db == pytest.approx(-3.01, abs=1.0)

    def test_telephony_strongly_attenuates_100hz(self):
        ratio_db = 20.0 * np.log10(_steady_band_ratio("telephony", 100.0))
        assert ratio_db < -25.0  # (300/100)^4 high-pass skirt → ≈ −38 dB

    def test_wideband_keeps_old_response(self):
        # legacy wideband behaviour: 150 Hz passes, near-7 kHz corner at −3 dB
        low_db = 20.0 * np.log10(_steady_band_ratio("wideband", 150.0))
        high_db = 20.0 * np.log10(_steady_band_ratio("wideband", 7000.0))
        assert low_db > -2.5
        assert high_db == pytest.approx(-3.01, abs=1.0)

    def test_band_param_changes_the_channel(self):
        tele = _steady_band_ratio("telephony", 150.0)
        wide = _steady_band_ratio("wideband", 150.0)
        assert wide > 10.0 * tele  # telephony HP rejects what wideband passes

    def test_unknown_band_rejected(self):
        with pytest.raises(ValueError, match="band"):
            MicChannelStage(band="ultrawide")


def test_room_stage_is_chunk_boundary_transparent():
    rng = np.random.default_rng(11)
    sig = rng.integers(-8000, 8000, 960, dtype=np.int16)
    whole = RoomStage()
    ref = np.frombuffer(whole.transform(sig.tobytes()), np.int16)
    chunked = RoomStage()
    parts = [chunked.transform(sig[i : i + CHUNK_SAMPLES].tobytes()) for i in range(0, 960, 320)]
    got = np.frombuffer(b"".join(parts), np.int16)
    assert np.array_equal(ref, got)  # state carry ⇒ identical to one-shot


class TestRoomEnvironment:
    def _impulse(self, environment: str | None, n: int = 1600) -> np.ndarray:
        delta = np.zeros(n, dtype=np.int16)
        delta[0] = 20_000
        stage = RoomStage(environment=environment)
        return np.frombuffer(stage.transform(delta.tobytes()), np.int16).astype(np.float64)

    def test_environments_vary_taps_and_impulse_response(self):
        default = self._impulse(None)
        responses = {}
        for env in ("cafe", "street", "office", "traffic-india", "crowd-chatter"):
            resp = self._impulse(env)
            responses[env] = resp
            assert not np.array_equal(resp, default)  # taps differ from default
        assert not np.array_equal(responses["cafe"], responses["street"])
        assert not np.array_equal(responses["traffic-india"], responses["office"])

    def test_street_traffic_decay_longer_than_cafe_crowd(self):
        def last_tap_ms(env: str) -> float:
            stage = RoomStage(environment=env)
            return max(stage._delays) / RATE * 1000.0

        assert last_tap_ms("street") > last_tap_ms("cafe")
        assert last_tap_ms("traffic-india") > last_tap_ms("crowd-chatter")

    def test_cafe_crowd_have_denser_early_taps_than_default(self):
        for env in ("cafe", "crowd-chatter"):
            stage = RoomStage(environment=env)
            assert len(stage._delays) > len(RoomStage()._delays)
            assert max(stage._delays) <= int(RATE * 60 / 1000)  # all early

    def test_environment_deterministic(self):
        chunk = np.random.default_rng(5).integers(-8000, 8000, 960, dtype=np.int16).tobytes()
        run = lambda: RoomStage(environment="street").transform(chunk)  # noqa: E731
        assert run() == run()

    def test_unknown_environment_rejected(self):
        with pytest.raises(ValueError, match="unknown room environment"):
            RoomStage(environment="subway")

    def test_builder_maps_known_bed_name_to_environment(self, tmp_path):
        import wave

        rng = np.random.default_rng(7)
        pcm = (rng.standard_normal(RATE) * 3000).astype(np.int16)
        path = tmp_path / "street.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        named = PerturbationSpec(id="e1", noise=NoiseSpec(bed="street", snr_db=8.0))
        chain, _ = chain_and_directives(named, bed_dir=tmp_path, scene=False)
        assert isinstance(chain.stages[0], NoiseStage)
        room_chain, _ = chain_and_directives(named, bed_dir=tmp_path)
        assert room_chain.stages[0].environment == "street"
        by_path = PerturbationSpec(id="e2", noise=NoiseSpec(bed=str(path), snr_db=8.0))
        chain_path, _ = chain_and_directives(by_path)
        assert chain_path.stages[0].environment is None


# ------------------------------------------------------ matched voice IR (C3)


class TestVoiceIRConvolution:
    SIG = np.random.default_rng(13).integers(-9000, 9000, 2400, dtype=np.int16)

    def _stage(self, env: str, wet: float = 0.2, seed: int = 17) -> RoomStage:
        return RoomStage(environment=env, ir_wet_mix=wet, ir_seed=seed)

    def test_chunked_filtering_equals_one_shot(self):
        sig = self.SIG
        whole = self._stage("cafe").transform(sig.tobytes())
        staged = self._stage("cafe")
        parts = [
            staged.transform(sig[i : i + CHUNK_SAMPLES].tobytes())
            for i in range(0, sig.size, CHUNK_SAMPLES)
        ]
        assert b"".join(parts) == whole

    def test_known_environments_get_rt60_matched_irs(self):
        for env, rt60 in RoomStage.RT60_S.items():
            stage = self._stage(env)
            assert stage._ir is not None
            assert stage._ir.size == int(RATE * rt60)
            head = float(np.sqrt(np.mean(stage._ir[: RATE // 10] ** 2)))
            tail = float(np.sqrt(np.mean(stage._ir[-RATE // 10 :] ** 2)))
            assert 20.0 * np.log10(head / tail) > 30.0  # exponential decay present

    def test_rt60_table_matches_plan_values(self):
        assert RoomStage.RT60_S == {
            "cafe": 0.35,
            "crowd-chatter": 0.45,
            "street": 0.6,
            "traffic-india": 0.6,
            "office": 0.3,
        }

    def test_ir_deterministic_per_seed_and_environment_sensitive(self):
        chunk = self.SIG.tobytes()
        assert self._stage("street", seed=3).transform(chunk) == self._stage(
            "street", seed=3
        ).transform(chunk)
        assert self._stage("street", seed=3).transform(chunk) != self._stage(
            "cafe", seed=3
        ).transform(chunk)

    def test_wet_mix_within_band_changes_output(self):
        chunk = self.SIG.tobytes()
        dryish = self._stage("office", wet=0.10).transform(chunk)
        wetter = self._stage("office", wet=0.30).transform(chunk)
        assert dryish != wetter

    def test_no_wet_mix_or_unknown_env_keeps_taps(self):
        assert RoomStage()._ir is None
        assert RoomStage(environment="cafe")._ir is None  # taps until builder opts in
        with pytest.raises(ValueError, match="unknown room environment"):
            RoomStage(environment="subway", ir_wet_mix=0.2)

    def test_builder_derives_wet_mix_in_band_for_named_environments(self, tmp_path):
        import wave

        rng = np.random.default_rng(7)
        pcm = (rng.standard_normal(RATE) * 3000).astype(np.int16)
        with wave.open(str(tmp_path / "cafe.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        wets = []
        for seed in range(12):
            spec = PerturbationSpec(
                id=f"w{seed}", noise=NoiseSpec(bed="cafe", snr_db=10.0), seed=seed
            )
            room, _ = chain_and_directives(spec, bed_dir=tmp_path)
            stage = room.stages[0]
            assert stage._ir is not None
            assert 0.10 - 1e-9 <= stage._wet_mix <= 0.30 + 1e-9  # uniform(0.10, 0.30)
            wets.append(round(stage._wet_mix, 6))
        assert len(set(wets)) > 1  # proximity persona varies per trial seed

    def test_builder_unnamed_bed_keeps_plain_room_stage(self, tmp_path):
        import wave

        rng = np.random.default_rng(7)
        pcm = (rng.standard_normal(RATE) * 3000).astype(np.int16)
        path = tmp_path / "bed.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        spec = PerturbationSpec(id="p", noise=NoiseSpec(bed=str(path), snr_db=8.0), seed=5)
        chain, _ = chain_and_directives(spec)
        assert chain.stages[0]._ir is None


# ------------------------------------------------------- Lombard survival (C3)


def _talk_pcm(rms_target: float, seconds: float = 1.6) -> bytes:
    """Deterministic voiced-ish multi-sine at a known RMS (telephony-band)."""
    t = np.arange(int(RATE * seconds)) / RATE
    x = (
        np.sin(2 * np.pi * 300 * t)
        + 0.6 * np.sin(2 * np.pi * 900 * t)
        + 0.4 * np.sin(2 * np.pi * 1800 * t)
        + 0.25 * np.sin(2 * np.pi * 2700 * t)
    )
    x *= rms_target / np.sqrt(np.mean(x**2))
    return np.clip(np.rint(x), -32000, 32000).astype(np.int16).tobytes()


def _post_mix_snr_db(tmp_path, talk_rms: float) -> float:
    """Measured post-chain SNR of a fixed bed under talker at ``talk_rms``."""
    spec = PerturbationSpec(
        id=f"lombard-{talk_rms:.0f}",
        noise=NoiseSpec(bed=_bed_wav(tmp_path), snr_db=10.0),
        seed=5,
    )
    chain, _ = chain_and_directives(spec)  # full default chain (scene=True)
    talk = _talk_pcm(talk_rms)
    speech_out, gap_out = [], []
    gap = b"\x00\x00" * CHUNK_SAMPLES
    step = 2 * CHUNK_SAMPLES  # bytes per 20 ms chunk
    for i in range(len(talk) // step):
        speech_out.append(chain.transform(talk[i * step : (i + 1) * step]))
        gap_out.append(chain.transform(gap))  # caller pauses between chunks

    def rms_of(chunks: list[bytes]) -> float:
        arr = np.concatenate([np.frombuffer(c, np.int16) for c in chunks]).astype(np.float64)
        return float(np.sqrt(np.mean(arr**2)))

    noise = rms_of(gap_out)
    mix = rms_of(speech_out)
    return 10.0 * np.log10(max(mix**2 - noise**2, 1e-9) / noise**2)


def test_louder_speech_yields_higher_post_mix_snr(tmp_path):
    """The old AGC-first order renormalized the voice before mixing, making
    SNR invariant to vocal effort. Through the full default chain a louder
    talker must now arrive at strictly higher measured SNR."""
    quiet = _post_mix_snr_db(tmp_path, talk_rms=823.0)  # −32 dBFS talker
    loud = _post_mix_snr_db(tmp_path, talk_rms=13_055.0)  # −8 dBFS talker
    assert loud - quiet >= 5.0
