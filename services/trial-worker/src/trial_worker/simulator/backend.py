"""Common simulator backend contract and backend selection.

The legacy text-brain + TTS implementation remains the default.  The native
backend is selected only by an explicit ``SimulatorConfig.backend`` value, so
old run payloads and fixtures keep their established behavior.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class SimulatorBackendKind(StrEnum):
    GEMINI_TTS = "gemini_tts"
    GEMINI_LIVE_NATIVE = "gemini_live_native"


@runtime_checkable
class SimulatorBackend(Protocol):
    """Audio-native portion shared by real and fake native implementations."""

    kind: SimulatorBackendKind

    async def connect(self, client: Any) -> Any: ...

    def feed_downlink_quantum(self, pcm_24k: bytes) -> None: ...

    def begin_downlink_activity(self) -> None: ...

    async def finish_downlink_activity(self) -> None: ...

    async def next_turn(self, *, initial: bool = False) -> Any: ...


def config_value(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def backend_kind(config: Any) -> SimulatorBackendKind:
    raw = str(config_value(config, "backend", SimulatorBackendKind.GEMINI_TTS.value))
    aliases = {
        "tts": SimulatorBackendKind.GEMINI_TTS,
        "gemini_tts": SimulatorBackendKind.GEMINI_TTS,
        "live": SimulatorBackendKind.GEMINI_LIVE_NATIVE,
        "live_native": SimulatorBackendKind.GEMINI_LIVE_NATIVE,
        "gemini_live": SimulatorBackendKind.GEMINI_LIVE_NATIVE,
        "gemini_live_native": SimulatorBackendKind.GEMINI_LIVE_NATIVE,
    }
    try:
        return aliases[raw]
    except KeyError:
        raise ValueError(f"unsupported simulator backend {raw!r}") from None


def make_simulator_backend(
    config: Any,
    *,
    state: Any,
    audit: Any,
) -> SimulatorBackend | None:
    """Construct the requested audio-native backend.

    ``None`` intentionally means "run the established brain + TTS path".
    Keeping that path in the worker avoids changing its synthesis prefetch,
    humanisation, perturbation and legacy artifact semantics.
    """
    kind = backend_kind(config)
    if kind is SimulatorBackendKind.GEMINI_TTS:
        return None
    from .live_native import VertexLiveSimulatorBackend

    return VertexLiveSimulatorBackend(config, state, audit)


__all__ = [
    "SimulatorBackend",
    "SimulatorBackendKind",
    "backend_kind",
    "config_value",
    "make_simulator_backend",
]
