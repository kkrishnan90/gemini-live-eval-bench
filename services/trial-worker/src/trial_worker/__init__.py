"""trial-worker: runs one evaluation trial end to end.

Phase 2 ships the *agent leg* — the Vertex Live session wrapper for
``gemini-live-2.5-flash-native-audio`` (spec §7.2): config builder, audit log
(``audit_log.jsonl``, spec §7.5), and the ``AgentLeg`` session runner with
transparent session resumption (spec §16 item 8).

Resolved SDK: **google-genai 2.11.0** (workspace lock; pinned floor ``>=1.0``).
"""

from .audit import AuditLog
from .config_builder import MODEL_ID, build_live_config
from .session import AgentLeg, AgentLegError, LegCallbacks
from .worker import TrialResult, TrialSpec, TrialWorker

__all__ = [
    "MODEL_ID",
    "AgentLeg",
    "AgentLegError",
    "AuditLog",
    "LegCallbacks",
    "TrialResult",
    "TrialSpec",
    "TrialWorker",
    "build_live_config",
]
