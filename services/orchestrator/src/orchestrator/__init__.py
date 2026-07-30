"""orchestrator: run fan-out, Pub/Sub consumer, §5.2 state machine,
concurrency governor and the §8 regeneration loop (Phase 7)."""

from .config import OrchestratorSettings
from .consumer import TrialConsumer, default_gate_runner, default_trial_runner
from .db import (
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    IllegalTransition,
    TrialStore,
    init_db,
    metadata,
)
from .fanout import TRIALS_TOPIC, plan_trials, publish_trials, topic_path
from .governor import DEFAULT_POOLS, Governor, governor_from_env
from .health import run_health
from .resolvers import BUILTIN_PERTURBATIONS, DbResolvers, resolve_perturbation
from .scoring import GcsArtifactUploader, default_score_runner

__all__ = [
    "BUILTIN_PERTURBATIONS",
    "DEFAULT_POOLS",
    "LEGAL_TRANSITIONS",
    "TERMINAL_STATES",
    "TRIALS_TOPIC",
    "DbResolvers",
    "Governor",
    "IllegalTransition",
    "OrchestratorSettings",
    "TrialConsumer",
    "TrialStore",
    "default_gate_runner",
    "default_trial_runner",
    "governor_from_env",
    "init_db",
    "metadata",
    "plan_trials",
    "publish_trials",
    "resolve_perturbation",
    "GcsArtifactUploader",
    "default_score_runner",
    "run_health",
    "topic_path",
]
