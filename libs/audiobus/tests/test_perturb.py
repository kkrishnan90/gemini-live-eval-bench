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
    NoiseStage,
    NoopStage,
    PerturbationChain,
    RoomStage,
    build_chain,
    chain_and_directives,
)
from eval_schemas import BargeInSpec, DegradationSpec, NoiseSpec, PerturbationSpec


def _sine_pcm(amplitude: float, n: int = 320) -> bytes:
    t = np.arange(n) / 16_000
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
    assert names == ["AgcStage", "RoomStage", "MicChannelStage"]
    chain_off, _ = chain_and_directives(None, scene=False)
    assert chain_off.stages == []


def test_agc_converges_hot_voice_to_target():
    stage = AgcStage()
    hot = (np.full(320, int(32768 * 10 ** (-8 / 20)), dtype=np.int16)).tobytes()  # −8 dBFS
    out = hot
    for _ in range(80):  # 1.6 s of chunks: plenty for ±0.5 dB/chunk
        out = stage.transform(hot)
    rms = np.sqrt(np.mean(np.frombuffer(out, np.int16).astype(np.float64) ** 2))
    target = 32768 * 10 ** (-20 / 20)
    assert rms == pytest.approx(target, rel=0.15)


def test_agc_freezes_gain_through_silence():
    stage = AgcStage()
    for _ in range(40):
        stage.transform((np.full(320, 4000, dtype=np.int16)).tobytes())
    g = stage._gain_db
    for _ in range(40):
        stage.transform(b"\x00" * 640)
    assert stage._gain_db == g


def test_mic_channel_kills_digital_black():
    stage = MicChannelStage(seed=3)
    out = np.frombuffer(stage.transform(b"\x00" * 640), np.int16).astype(np.float64)
    assert 0.0 < np.sqrt(np.mean(out**2)) < 60.0  # faint floor, ~−60 dBFS


def test_room_stage_is_chunk_boundary_transparent():
    rng = np.random.default_rng(11)
    sig = rng.integers(-8000, 8000, 960, dtype=np.int16)
    whole = RoomStage()
    ref = np.frombuffer(whole.transform(sig.tobytes()), np.int16)
    chunked = RoomStage()
    parts = [chunked.transform(sig[i : i + 320].tobytes()) for i in range(0, 960, 320)]
    got = np.frombuffer(b"".join(parts), np.int16)
    assert np.array_equal(ref, got)  # state carry ⇒ identical to one-shot
