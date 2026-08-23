"""Run fan-out (§5.1 scheduler): configs × scenarios × perturbations × k.

``plan_trials`` is pure and deterministic: the same run always produces the
same trial ids (``{run_id}-{config}-{scenario}-{pert|clean}-t{n}``), so
regeneration, resumption and idempotent re-publish all key off stable ids.

``publish_trials`` pushes the messages to the Pub/Sub trials topic. The
client honours ``PUBSUB_EMULATOR_HOST`` natively; publish futures carry a
short timeout so a missing emulator fails fast instead of hanging.
"""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from typing import Any

from eval_schemas import Run

__all__ = ["TRIALS_TOPIC", "plan_trials", "publish_trials", "topic_path"]

#: default topic id (matches scripts/dev/bootstrap_pubsub.py).
TRIALS_TOPIC = "gemini-live-eval-trials"


def plan_trials(
    run: Run,
    scenarios: list[str] | None = None,
    configs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Expand a run into TrialSpec-shaped queue messages.

    Per (config, scenario): ``k_clean`` clean trials plus ``k_perturbed``
    trials per perturbation. ``scenarios``/``configs`` default to the run's
    own sets (overridable for partial fan-out, e.g. re-planning).
    """
    scenarios = scenarios if scenarios is not None else run.scenario_set
    configs = configs if configs is not None else run.agent_config_ids
    simulator = getattr(run, "simulator_config", None)
    simulator_snapshot = (
        simulator.model_dump(mode="json")
        if simulator is not None and hasattr(simulator, "model_dump")
        else simulator
    )
    simulator_hash = getattr(run, "simulator_config_hash", None)
    evidence_identity = run.metadata.get("condition_evidence_instrument")
    messages: list[dict[str, Any]] = []
    for config_id in configs:
        for scenario_id in scenarios:
            conditions: list[tuple[str | None, int]] = [(None, run.k_clean)]
            conditions += [(p, run.k_perturbed) for p in run.perturbations]
            for perturbation_id, k in conditions:
                cond = perturbation_id if perturbation_id is not None else "clean"
                for n in range(k):
                    trial_id = f"{run.run_id}-{config_id}-{scenario_id}-{cond}-t{n}"
                    message = {
                        "trial_id": trial_id,
                        "run_id": run.run_id,
                        "scenario_id": scenario_id,
                        "agent_config_id": config_id,
                        "perturbation_id": perturbation_id,
                        "trial_index": n,
                        # Independent but exactly reproducible caller/acoustic
                        # realization for every planned trial. Repeated trials
                        # must not all fall back to TrialSpec.seed == 0.
                        "seed": int.from_bytes(
                            hashlib.sha256(trial_id.encode()).digest()[:8], "big"
                        ),
                    }
                    if simulator_snapshot is not None:
                        # Immutable per-run snapshot: workers never re-resolve
                        # mutable simulator defaults after launch.
                        message["simulator_config"] = deepcopy(simulator_snapshot)
                        message["simulator_config_hash"] = simulator_hash
                    if evidence_identity is not None:
                        message["condition_evidence_instrument"] = deepcopy(evidence_identity)
                    messages.append(message)
    return messages


def topic_path(project: str, topic_id: str = TRIALS_TOPIC) -> str:
    return f"projects/{project}/topics/{topic_id}"


def publish_trials(
    messages: list[dict[str, Any]],
    *,
    project: str | None = None,
    topic_id: str = TRIALS_TOPIC,
    publisher: Any = None,
    timeout: float = 10.0,
) -> int:
    """Publish trial messages to the trials topic; returns the count.

    Emulator-aware: the Pub/Sub client picks up ``PUBSUB_EMULATOR_HOST``
    automatically. Each publish future is awaited with ``timeout`` so an
    unreachable broker raises quickly.
    """
    from google.cloud import pubsub_v1  # deferred: heavy import

    project = project or os.environ.get("GOOGLE_CLOUD_PROJECT", "account-pocs")
    publisher = publisher if publisher is not None else pubsub_v1.PublisherClient()
    path = topic_path(project, topic_id)
    futures = [
        publisher.publish(path, json.dumps(m).encode("utf-8"), trial_id=m["trial_id"])
        for m in messages
    ]
    for f in futures:
        f.result(timeout=timeout)
    return len(messages)
