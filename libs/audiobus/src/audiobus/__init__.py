"""Audio bus for the Live Eval Bench (spec §7.3).

The bus is the timing ground truth of every trial: downhill (model→speaker)
audio is played on a simulated real-time clock, uphill (user→model) audio is
paced at wall-clock rate through the perturbation chain, and everything is
recorded against one injected Clock.
"""

from audiobus.mic import MIC_PREFILL_MS, MicStream
from audiobus.perturb import GainStage, NoopStage, PerturbationChain, build_chain
from audiobus.playout import PlayoutQueue
from audiobus.recorder import ChannelRecorder, JsonlEventSink, TrialRecorder
from audiobus.types import (
    BYTES_PER_SAMPLE,
    CHUNK_MS_DEFAULT,
    JITTER_TARGET_MS_DEFAULT,
    SAMPLE_RATE_AGENT,
    SAMPLE_RATE_USER,
    Clock,
    EventSink,
    ListSink,
    PerturbationStage,
    VirtualClock,
    WallClock,
    pcm_duration_ms,
)
from audiobus.uplink import Pacer, StreamingResampler16k, chunk_pcm, resample_to_16k

__all__ = [
    "BYTES_PER_SAMPLE",
    "CHUNK_MS_DEFAULT",
    "JITTER_TARGET_MS_DEFAULT",
    "MIC_PREFILL_MS",
    "SAMPLE_RATE_AGENT",
    "SAMPLE_RATE_USER",
    "ChannelRecorder",
    "Clock",
    "EventSink",
    "GainStage",
    "JsonlEventSink",
    "ListSink",
    "MicStream",
    "NoopStage",
    "Pacer",
    "StreamingResampler16k",
    "PerturbationChain",
    "PerturbationStage",
    "PlayoutQueue",
    "TrialRecorder",
    "VirtualClock",
    "WallClock",
    "build_chain",
    "chunk_pcm",
    "pcm_duration_ms",
    "resample_to_16k",
]
