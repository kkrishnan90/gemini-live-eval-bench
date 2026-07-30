#!/usr/bin/env python3
"""LEGACY SYNTHETIC FALLBACK — generate placeholder noise beds (spec §11.2).

The committed cafe/street/office beds are now REAL ambient recordings (CC0,
see README.md). This script is kept only as an offline/license-free fallback;
running it OVERWRITES the real recordings with synthetic noise (restore them
from git afterwards).

Seeded and deterministic: running this script always reproduces the same
three 10 s, 16 kHz, 16-bit mono WAVs:

- ``cafe.wav``   — brown noise + amplitude-modulated speech-band ("babble-ish")
                   band noise.
- ``street.wav`` — pink noise + low-frequency rumble.
- ``office.wav`` — low white noise + a 50 Hz-ish mains hum (+ 3rd harmonic).

These are PLACEHOLDER beds: statistically plausible spectra, not real
recordings. Replace them with real café/street/office recordings for
production runs (see README.md). numpy-only on purpose — no scipy needed.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

RATE = 16_000
DURATION_S = 10.0
SEED = 1106  # phase 11, task .1 — arbitrary but pinned
PEAK = 0.5  # normalize each bed to half full scale; the mixer sets level

OUT_DIR = Path(__file__).resolve().parent
N = int(RATE * DURATION_S)


def _bandpass(x: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Brick-wall FFT band-pass (fine for synthetic beds)."""
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / RATE)
    spectrum[(freqs < lo_hz) | (freqs > hi_hz)] = 0.0
    return np.fft.irfft(spectrum, n=x.size)


def _shaped_noise(rng: np.random.Generator, exponent: float) -> np.ndarray:
    """1/f**exponent noise via spectral shaping (0=white, 1=pink, 2=brown)."""
    spectrum = np.fft.rfft(rng.standard_normal(N))
    freqs = np.fft.rfftfreq(N, d=1.0 / RATE)
    scale = np.ones_like(freqs)
    scale[1:] = freqs[1:] ** (-exponent / 2.0)
    scale[0] = 0.0  # no DC
    return np.fft.irfft(spectrum * scale, n=N)


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.max(np.abs(x))


def cafe(rng: np.random.Generator) -> np.ndarray:
    brown = _norm(_shaped_noise(rng, 2.0))
    # "Babble-ish": speech-band noise, slowly amplitude-modulated like a
    # crowd swelling and fading.
    band = _norm(_bandpass(rng.standard_normal(N), 300.0, 3000.0))
    t = np.arange(N) / RATE
    swell = 0.55 + 0.45 * np.sin(2 * np.pi * 0.31 * t + 1.0) * np.sin(2 * np.pi * 0.07 * t)
    return 0.6 * brown + 0.4 * band * swell


def street(rng: np.random.Generator) -> np.ndarray:
    pink = _norm(_shaped_noise(rng, 1.0))
    rumble = _norm(_bandpass(rng.standard_normal(N), 20.0, 120.0))
    return 0.7 * pink + 0.5 * rumble


def office(rng: np.random.Generator) -> np.ndarray:
    white = _norm(rng.standard_normal(N))
    t = np.arange(N) / RATE
    hum = np.sin(2 * np.pi * 50.0 * t) + 0.35 * np.sin(2 * np.pi * 150.0 * t)
    return 0.25 * white + 0.15 * _norm(hum)


def write_wav(path: Path, signal: np.ndarray) -> None:
    pcm = np.clip(np.rint(_norm(signal) * PEAK * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main() -> None:
    for name, maker in (("cafe", cafe), ("street", street), ("office", office)):
        # str hash() is salted per process; derive a stable per-bed subseed.
        rng = np.random.default_rng([SEED, sum(name.encode())])
        path = OUT_DIR / f"{name}.wav"
        write_wav(path, maker(rng))
        print(f"wrote {path} ({DURATION_S:.0f}s @ {RATE} Hz)")


if __name__ == "__main__":
    main()
