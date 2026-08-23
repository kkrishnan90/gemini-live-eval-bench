"""Downlink scene tests: make_downlink_renderer + EchoStage (plan §2 W2)."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from audiobus.downlink import (
    EARPIECE_GAIN_DB,
    ECHO_GAIN_DB,
    EchoStage,
    make_downlink_renderer,
)
from audiobus.types import SAMPLE_RATE_AGENT, SAMPLE_RATE_USER, PerturbationStage


def sine_pcm(sample_rate: int, freq_hz: float, duration_ms: int, amp: float = 12000.0) -> bytes:
    n = sample_rate * duration_ms // 1000
    samples = (
        int(amp * math.sin(2 * math.pi * freq_hz * i / sample_rate)) for i in range(n)
    )
    return struct.pack(f"<{n}h", *samples)


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


# ---------------------------------------------------------------------------
# make_downlink_renderer: band, gain, room tone, determinism, safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("freq_hz", "in_band"),
    [(100.0, False), (500.0, True), (2000.0, True), (5000.0, False)],
)
def test_renderer_telephony_band_limit(freq_hz: float, in_band: bool) -> None:
    render = make_downlink_renderer(seed=0)
    src = sine_pcm(SAMPLE_RATE_AGENT, freq_hz, 200)
    out = np.frombuffer(render(src), dtype=np.int16)
    src_i = np.frombuffer(src, dtype=np.int16)
    # interior only: skip the filter's start-up transient (~17 ms each side)
    ratio = rms(out[400:4000]) / rms(src_i[400:4000])
    if in_band:
        # −6 dB earpiece gain ≈ 0.501, ± ripple/rounding slack
        assert 0.42 < ratio < 0.60
    else:
        # ≥10 dB of extra rejection beyond the −6 dB gain
        assert ratio < 0.18


def test_renderer_room_tone_faint_seeded_and_deterministic() -> None:
    r1, r1b, r2 = (make_downlink_renderer(s) for s in (7, 7, 8))
    silence = b"\x00\x00" * SAMPLE_RATE_AGENT  # 1 s of digital black in…
    out1, out1b, out2 = r1(silence), r1b(silence), r2(silence)
    tone_rms = rms(np.frombuffer(out1, dtype=np.int16))
    # faint — audible air at a phone at the ear, nowhere near speech level
    assert 2.0 < tone_rms < 200.0
    assert out1 == out1b  # same seed → byte-identical rendering
    assert out1 != out2  # different seed → different room tone


def test_renderer_clipping_safe_and_length_preserved() -> None:
    render = make_downlink_renderer(seed=3)
    loud = np.full(SAMPLE_RATE_AGENT // 5, 32767, dtype=np.int16).tobytes()
    out = np.frombuffer(render(loud), dtype=np.int16)
    assert out.size == SAMPLE_RATE_AGENT // 5
    assert out.min() >= -32768
    assert out.max() <= 32767


def test_renderer_deterministic_across_instances_and_chunk_seams() -> None:
    pcm = sine_pcm(SAMPLE_RATE_AGENT, 820.0, 300)
    whole = make_downlink_renderer(11)(pcm)

    chunked_render = make_downlink_renderer(11)
    chunked = b"".join(chunked_render(pcm[i : i + 960]) for i in range(0, len(pcm), 960))
    assert chunked == whole  # carried filter state: chunking adds no seams

    fresh = make_downlink_renderer(11)(pcm)
    assert fresh == whole


def test_renderer_empty_passthrough() -> None:
    assert make_downlink_renderer(0)(b"") == b""


def test_renderer_gain_constant_documented() -> None:
    assert EARPIECE_GAIN_DB == -6.0


# ---------------------------------------------------------------------------
# EchoStage: delay, level, reset, protocol
# ---------------------------------------------------------------------------


def measure_echo_delay_samples(stage: EchoStage, max_chunks: int = 30) -> int:
    """Feed one agent impulse through the stage and locate it in the uplink."""
    stage.push_agent(np.array([20000], dtype=np.int16).tobytes())
    consumed = 0
    for _ in range(max_chunks):
        out = np.frombuffer(stage.transform(b"\x00\x00" * 320), dtype=np.int16)
        nonzero = np.flatnonzero(out)
        if nonzero.size:
            return consumed + int(nonzero[0])
        consumed += out.size
    raise AssertionError("echo impulse never appeared within the search window")


@pytest.mark.parametrize("seed", range(8))
def test_echo_delay_within_seeded_40_120ms_bounds(seed: int) -> None:
    delay_samples = measure_echo_delay_samples(EchoStage(seed=seed))
    assert 640 <= delay_samples <= 1920  # 40–120 ms @ 16 kHz


def test_echo_deterministic_per_seed_and_reset_redraws_same_delay() -> None:
    assert measure_echo_delay_samples(EchoStage(seed=5)) == measure_echo_delay_samples(
        EchoStage(seed=5)
    )
    stage = EchoStage(seed=5)
    before = measure_echo_delay_samples(stage)
    stage.reset()
    assert measure_echo_delay_samples(stage) == before


def test_echo_mixes_at_minus_28db_into_silent_uplink() -> None:
    stage = EchoStage(seed=1)
    amp = 10000
    stage.push_agent(np.full(SAMPLE_RATE_USER // 5, amp, dtype=np.int16).tobytes())
    chunks = [np.frombuffer(stage.transform(b"\x00\x00" * 320), dtype=np.int16) for _ in range(16)]
    echo_region = np.concatenate(chunks)[2200:3200]  # past max delay, inside pushed extent
    expected = amp * 10.0 ** (ECHO_GAIN_DB / 20.0)
    assert abs(float(np.mean(echo_region)) - expected) <= 1.5
    assert float(np.std(echo_region.astype(np.float64))) < 2.0


def test_echo_empty_buffer_is_passthrough() -> None:
    stage = EchoStage(seed=0)
    chunk = sine_pcm(SAMPLE_RATE_USER, 440.0, 40)
    assert stage.transform(chunk) == chunk
    stage.push_agent(b"")  # empty pushes are no-ops
    assert stage.transform(chunk) == chunk


def test_echo_reset_clears_buffered_agent_audio() -> None:
    stage = EchoStage(seed=2)
    stage.push_agent(np.full(SAMPLE_RATE_USER, 20000, dtype=np.int16).tobytes())
    stage.reset()
    chunk = b"\x00\x00" * 320
    for _ in range(10):
        assert stage.transform(chunk) == chunk


def test_echo_satisfies_perturbation_stage_protocol() -> None:
    stage = EchoStage()
    assert isinstance(stage, PerturbationStage)  # duck-typed runtime protocol
    assert callable(stage.transform)
    assert callable(stage.reset)


def test_echo_survives_uneven_push_transform_interleaving() -> None:
    """Absolute index bookkeeping: several pushes between transforms must not
    skew the delay or the level."""
    stage = EchoStage(seed=3)
    amp = 8000
    for _ in range(5):  # burst-push 100 ms of agent audio before transforming
        stage.push_agent(np.full(640, amp, dtype=np.int16).tobytes())
    outs = [np.frombuffer(stage.transform(b"\x00\x00" * 1600), dtype=np.int16) for _ in range(4)]
    region = np.concatenate(outs)[2200:3200]  # steady-state echo span
    expected = amp * 10.0 ** (ECHO_GAIN_DB / 20.0)
    assert abs(float(np.mean(region)) - expected) <= 1.5
