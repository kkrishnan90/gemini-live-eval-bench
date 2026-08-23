"""User simulator: brain (what to say) + turn policy (when to say it).

Spec §7.4. The TTS leg lives in ``trial_worker.tts`` (separate module); the
Phase-4.4 wiring composes brain + policy + tts into the full simulated user.
"""

from trial_worker.simulator.backend import (
    SimulatorBackend,
    SimulatorBackendKind,
    backend_kind,
    make_simulator_backend,
)
from trial_worker.simulator.brain import (
    DEFAULT_BRAIN_MODEL,
    END_CALL_DECLARATION,
    END_CALL_REASONS,
    BrainTurn,
    SimulatorBrain,
)
from trial_worker.simulator.live_native import (
    NativeSimulatorStream,
    NativeSimulatorTurn,
    VertexLiveSimulatorBackend,
    build_live_simulator_config,
)
from trial_worker.simulator.policy import (
    AgentPlayout,
    TurnPolicy,
    TurnTrigger,
    gap_range_for_persona,
)
from trial_worker.simulator.state import CallerAction, SimulatorState, SimulatorStateMachine

__all__ = [
    "DEFAULT_BRAIN_MODEL",
    "END_CALL_DECLARATION",
    "END_CALL_REASONS",
    "AgentPlayout",
    "BrainTurn",
    "CallerAction",
    "NativeSimulatorTurn",
    "NativeSimulatorStream",
    "SimulatorBackend",
    "SimulatorBackendKind",
    "SimulatorBrain",
    "SimulatorState",
    "SimulatorStateMachine",
    "TurnPolicy",
    "TurnTrigger",
    "VertexLiveSimulatorBackend",
    "backend_kind",
    "build_live_simulator_config",
    "gap_range_for_persona",
    "make_simulator_backend",
]
