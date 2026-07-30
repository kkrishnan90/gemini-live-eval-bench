"""eval-gate: the §8 validation gate + regeneration policy.

Phase 7: Gate 1 (deterministic valid-end), Gate 2 (behavioral fidelity),
Gate 3 (user speech fidelity, per-turn WAV slicing), and the pure
requeue-vs-FailedInfra decision (cap 3).
"""

from .gate import (
    GATE_REPORT_FILENAME,
    GateReport,
    WavData,
    read_wav,
    run_gate,
    slice_user_turns,
)
from .regen import RERUN_CAP, next_action
from .valid_end import END_REASONS_VALID, GateOutcome, check_valid_end

__all__ = [
    "END_REASONS_VALID",
    "GATE_REPORT_FILENAME",
    "RERUN_CAP",
    "GateOutcome",
    "GateReport",
    "WavData",
    "check_valid_end",
    "next_action",
    "read_wav",
    "run_gate",
    "slice_user_turns",
]
