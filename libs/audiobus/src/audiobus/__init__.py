"""Audio bus for the Live Eval Bench (spec §7.3).

The bus is the timing ground truth of every trial: downhill (model→speaker)
audio is played on a simulated real-time clock, uphill (user→model) audio is
paced at wall-clock rate through the perturbation chain, and everything is
recorded against one injected Clock.
"""

from audiobus.mic import MIC_PREFILL_MS, MicStream
from audiobus.perturb import (
    ALawStage,
    AmrWbStage,
    DropStage,
    G711Stage,
    GainStage,
    GilbertElliottDropStage,
    JitterStage,
    MuLawStage,
    NetworkJitterStage,
    NoopStage,
    PerturbationChain,
    build_chain,
)
from audiobus.playout import PlayoutQueue, apply_raised_cosine_decay, raised_cosine_decay
from audiobus.recorder import (
    DEFAULT_COMFORT_NOISE_DBFS,
    ChannelRecorder,
    JsonlEventSink,
    TrialRecorder,
    apply_telephony_filter,
)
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
    "ALawStage",
    "AmrWbStage",
    "BYTES_PER_SAMPLE",
    "CHUNK_MS_DEFAULT",
    "DEFAULT_COMFORT_NOISE_DBFS",
    "DropStage",
    "G711Stage",
    "GainStage",
    "GilbertElliottDropStage",
    "JITTER_TARGET_MS_DEFAULT",
    "JitterStage",
    "JsonlEventSink",
    "ListSink",
    "MIC_PREFILL_MS",
    "MicStream",
    "MuLawStage",
    "NetworkJitterStage",
    "NoopStage",
    "Pacer",
    "PerturbationChain",
    "PerturbationStage",
    "PlayoutQueue",
    "SAMPLE_RATE_AGENT",
    "SAMPLE_RATE_USER",
    "StreamingResampler16k",
    "TrialRecorder",
    "VirtualClock",
    "WallClock",
    "apply_raised_cosine_decay",
    "apply_telephony_filter",
    "build_chain",
    "ChannelRecorder",
    "Clock",
    "EventSink",
    "chunk_pcm",
    "pcm_duration_ms",
    "raised_cosine_decay",
    "resample_to_16k",
]
