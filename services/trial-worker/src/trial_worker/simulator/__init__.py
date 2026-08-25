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
    BackchannelPolicy,
    TurnPolicy,
    TurnTrigger,
    cognitive_think_pause,
    ex_gaussian_variate,
    gap_range_for_persona,
    has_alphanumeric_entity,
    sample_fto,
)
from trial_worker.simulator.state import (
    AffectiveState,
    CallerAction,
    SimulatorState,
    SimulatorStateMachine,
)

__all__ = [
    "DEFAULT_BRAIN_MODEL",
    "END_CALL_DECLARATION",
    "END_CALL_REASONS",
    "AffectiveState",
    "AgentPlayout",
    "BackchannelPolicy",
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
    "cognitive_think_pause",
    "ex_gaussian_variate",
    "gap_range_for_persona",
    "has_alphanumeric_entity",
    "make_simulator_backend",
    "sample_fto",
]
