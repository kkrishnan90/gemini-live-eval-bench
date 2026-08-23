"""Downlink scene: caller-heard agent rendering + acoustic echo (v0.9.0).

Two pieces of the deployment-faithful playback path (realism plan §1,
D-MASTER / D-ECHO):

- :func:`make_downlink_renderer` renders the model's 24 kHz agent PCM the way
  the caller actually hears it: telephony band-limited (300–3400 Hz), at
  earpiece/speaker gain (−6 dB), with a faint seeded room tone — a phone at
  the ear is neither digital-black silent nor wideband-loud. Raw model audio
  is still recorded verbatim in ``agent.wav``; the renderer output is what
  lands in ``agent_heard.wav`` and the listening master.
- :class:`EchoStage` is an uphill chain stage fed by the playout loop
  (:meth:`EchoStage.push_agent`, agent quanta resampled to 16 kHz): it mixes
  a delayed copy of the played agent audio back into the uplink at −28 dB
  with a 40–120 ms seeded-jittered delay — the acoustic echo every real
  handset produces (finding A7). The delay is drawn once per ``reset()`` and
  stays constant within a trial.

Both are deterministic per seed and clipping-safe.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.signal import butter, lfilter

from audiobus.types import SAMPLE_RATE_AGENT

__all__ = ["EchoStage", "make_downlink_renderer"]

_INT16_MIN = -32768
_INT16_MAX = 32767

#: Sample rate of the downhill (model→speaker) agent leg.
DOWNLINK_SAMPLE_RATE = SAMPLE_RATE_AGENT
#: Telephony passband rendered through the earpiece (plan W2 #1).
DOWNLINK_BAND_HZ = (300.0, 3400.0)
_DOWNLINK_BAND_ORDER = 4
#: Earpiece/speaker reproduction gain.
EARPIECE_GAIN_DB = -6.0
#: Faint room tone leaked into the earpiece cup, applied before earpiece gain.
ROOM_TONE_DBFS = -56.0

#: Acoustic echo coupling from earpiece back into the mic (D-ECHO).
ECHO_GAIN_DB = -28.0
#: Seeded jitter range for the echo delay, in milliseconds.
ECHO_DELAY_MS = (40.0, 120.0)


def make_downlink_renderer(seed: int) -> Callable[[bytes], bytes]:
    """Build the caller-heard rendering transform for one trial.

    24 kHz 16-bit LE mono agent PCM in, same-rate / same-length PCM out:
    4th-order Butterworth band-pass (300–3400 Hz), −6 dB earpiece gain, and a
    faint seeded band-limited room tone so silence is air, not digital black.
    Filter state is carried across calls, so rendering a stream chunk-by-
    chunk is bit-identical to rendering it whole; the room-tone RNG makes the
    transform deterministic for a given ``seed``.
    """
    nyquist = DOWNLINK_SAMPLE_RATE / 2.0
    b, a = butter(
        _DOWNLINK_BAND_ORDER,
        (DOWNLINK_BAND_HZ[0] / nyquist, DOWNLINK_BAND_HZ[1] / nyquist),
        btype="bandpass",
    )
    zi_shape = max(len(a), len(b)) - 1
    gain = 10.0 ** (EARPIECE_GAIN_DB / 20.0)
    tone_rms = 32768.0 * 10.0 ** (ROOM_TONE_DBFS / 20.0)
    rng = np.random.default_rng(seed)
    zi = np.zeros(zi_shape)

    def render(pcm: bytes) -> bytes:
        nonlocal zi
        if not pcm:
            return pcm
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
        tone = rng.standard_normal(x.size) * tone_rms
        y, zi = lfilter(b, a, x + tone, zi=zi)
        out = np.clip(np.rint(y * gain), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    return render


class EchoStage:
    """Acoustic echo: played agent audio leaks back into the uplink (D-ECHO).

    The worker feeds every played agent quantum (resampled to the uphill
    16 kHz rate) into :meth:`push_agent`; :meth:`transform` — the standard
    ``PerturbationStage`` protocol — mixes the agent audio delayed by a
    seeded 40–120 ms jittered delay (drawn once per ``reset``, constant
    within a trial) into the uphill chunk at −28 dB. Bookkeeping uses
    absolute sample indices on both streams (which advance at the same
    real-time rate), so push/transform interleaving and chunk sizes cannot
    skew the delay. With no agent audio buffered the stage is a pure
    passthrough; echo decays naturally once playout stops (the delay window
    drains through successive transforms).
    """

    #: Ring-buffer cap beyond the delay window (belt & braces against a
    #: stalled uplink letting push_agent grow history unboundedly).
    MAX_HISTORY_S = 1.0

    def __init__(self, sample_rate: int = 16_000, seed: int = 0) -> None:
        self.sample_rate = sample_rate
        self._seed = seed
        self._gain = 10.0 ** (ECHO_GAIN_DB / 20.0)
        self._max_history = int(self.MAX_HISTORY_S * sample_rate)
        self.reset()

    def reset(self) -> None:
        """Re-draw the echo delay from the seed and drop buffered agent audio."""
        self._rng = np.random.default_rng(self._seed)
        delay_ms = float(self._rng.uniform(*ECHO_DELAY_MS))
        self._delay = max(1, round(delay_ms * self.sample_rate / 1000.0))
        self._hist = np.zeros(0, dtype=np.float64)
        self._origin = 0  # absolute agent-stream index of _hist[0]
        self._pushed = 0  # total agent samples ever pushed
        self._consumed = 0  # total uphill samples ever transformed

    def push_agent(self, pcm_16k: bytes) -> None:
        """Buffer one played agent quantum (16 kHz 16-bit LE mono)."""
        if not pcm_16k:
            return
        samples = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float64)
        self._hist = np.concatenate([self._hist, samples])
        self._pushed += samples.size
        self._trim()

    def transform(self, chunk: bytes) -> bytes:
        if not chunk or self._pushed == 0:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        # Uphill sample i (absolute index self._consumed + i) echoes the
        # agent sample played self._delay samples earlier.
        idx = self._consumed - self._delay + np.arange(x.size)
        echo = np.zeros(x.size, dtype=np.float64)
        valid = (idx >= self._origin) & (idx < self._pushed)
        echo[valid] = self._hist[idx[valid] - self._origin]
        self._consumed += x.size
        self._trim()
        out = np.clip(np.rint(x + self._gain * echo), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def _trim(self) -> None:
        """Drop history that can never be echoed again; cap runaway growth."""
        keep_from = max(self._consumed - self._delay, self._pushed - self._max_history)
        drop = min(self._hist.size, max(0, keep_from - self._origin))
        if drop:
            self._hist = self._hist[drop:]
            self._origin += drop
