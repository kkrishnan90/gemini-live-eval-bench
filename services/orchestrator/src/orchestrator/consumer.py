"""Pub/Sub trial consumer: claim → govern → run → gate → score/regen (§5, §8).

Ack discipline (at-least-once queue, DB is the source of truth):

* **ack** only after the deciding DB transition has committed — scored,
  requeued (rerun_count bumped + message republished), failed_infra, or an
  idempotent skip (trial already terminal / claimed elsewhere).
* **nack** on any crash mid-trial: the row returns to ``queued`` before
  redelivery, so monitoring never reports a non-existent active execution.
  Poisoned messages exhaust Pub/Sub delivery attempts and
  land in the DLQ (``gemini-live-eval-trials-dlq``).
* A duplicate delivery of a trial that is mid-pipeline (completed/validating
  under another consumer) or already terminal is **acked and skipped** —
  re-read guard before claiming plus the claim CAS make processing
  idempotent.
* Terminal failure ``end_reason`` is honest: ``nonrecoverable_configuration``
  (config lookup failed), ``delivery_attempts_exhausted`` (the actual
  max-delivery case), or ``post_execution_failure`` (run finished but
  gate/score/upload crashed).
* A CAS race lost to a concurrent execution (IllegalTransition on the
  deciding or recovery transition) is contained per message — terminal row
  → ack (obsolete message), live row → nack — and never escapes into the
  pull loop.

The trial runner and gate runner are injected callables so tests use fakes;
:func:`default_trial_runner` wires ``trial_worker.TrialWorker`` in-process
(the orchestrator shells into the same process for now) and
:func:`default_gate_runner` wires ``eval_gate.run_gate`` with real judges.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

from eval_evidence import (
    evidence_instrument_identity,
    evidence_instrument_series_key,
    validate_scenario_evidence,
)
from eval_gate import GateReport, next_action, run_gate
from eval_schemas import AgentConfig, PerturbationSpec, Scenario, SimulatorConfig, TrialState
from trial_worker.worker import TrialResult, TrialSpec, TrialWorker

from .db import TERMINAL_STATES, TrialStore
from .governor import Governor

__all__ = [
    "TrialConsumer",
    "default_gate_runner",
    "default_trial_runner",
    "execution_artifacts_dir",
    "live_connection_weight",
]

logger = logging.getLogger(__name__)

#: States owned by another execution's post-run pipeline: a duplicate
#: delivery must never re-execute a trial that is completed/validating.
_MID_PIPELINE_STATES = frozenset({TrialState.COMPLETED, TrialState.VALIDATING})


def _simulator_backend(msg: dict[str, Any]) -> str:
    """Return the resolved caller backend from a queue message.

    Queue payloads are JSON dictionaries in production, while unit tests and
    integration glue may hand us a Pydantic object.  Missing configuration is
    the backwards-compatible Gemini-TTS control.
    """
    config = msg.get("simulator_config")
    if config is None:
        return "gemini_tts"
    if isinstance(config, dict):
        return str(config.get("backend", "gemini_tts"))
    return str(getattr(config, "backend", "gemini_tts"))


def live_connection_weight(msg: dict[str, Any]) -> int:
    """Actual Vertex Live connections occupied by one trial."""
    return 2 if _simulator_backend(msg) == "gemini_live_native" else 1


def execution_artifacts_dir(artifacts_root: str | Path, trial_id: str) -> Path:
    """Unique local scratch dir for ONE execution of a trial.

    Keyed by trial_id **plus** a per-execution suffix: a redelivered message
    racing a gate-rerun republish can execute the same trial concurrently,
    and a shared ``/tmp/artifacts/<trial_id>/`` dir let the later execution's
    ``ChannelRecorder`` (``wave.open(path, 'wb')``) truncate ``agent.wav`` to
    zero bytes while the earlier one's scorer was reading it. Only this local
    scratch path carries the suffix — the durable GCS layout
    (``trials/<run>/<trial_id>/…``) is unchanged. Downstream steps must reuse
    the execution's own handle (``TrialResult.artifacts`` paths), never
    re-derive the dir from ``trial_id``.
    """
    return Path(artifacts_root) / f"{trial_id}--{uuid4().hex}"


def _resolve_simulator_snapshot(msg: dict[str, Any]) -> tuple[SimulatorConfig, str | None]:
    """Verify and parse the immutable queue snapshot without side effects."""

    raw = msg.get("simulator_config")
    if raw is None:
        return SimulatorConfig(), None
    payload = raw.model_dump(mode="json") if hasattr(raw, "model_dump") else raw
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    actual_hash = hashlib.sha256(canonical).hexdigest()
    expected_hash = msg.get("simulator_config_hash")
    if expected_hash is not None and expected_hash != actual_hash:
        raise LookupError("simulator_config_hash does not match queue snapshot")
    try:
        simulator_config = SimulatorConfig.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - malformed queue config is terminal
        raise LookupError(f"invalid simulator_config queue snapshot: {exc}") from exc
    if simulator_config.condition_evidence_mode == "harness_evidence" and expected_hash is None:
        raise LookupError("harness_evidence queue message lacks simulator_config_hash")
    return simulator_config, actual_hash


def _validate_queue_instrument_identity(
    msg: dict[str, Any], simulator_config: SimulatorConfig, simulator_config_hash: str | None
) -> None:
    """Reject planner/consumer instrument skew while tolerating future keys."""

    identity = msg.get("condition_evidence_instrument")
    mode = simulator_config.condition_evidence_mode
    if identity is None:
        if mode == "harness_evidence":
            raise LookupError("harness_evidence queue message lacks instrument identity")
        return
    if not isinstance(identity, dict):
        raise LookupError("condition_evidence_instrument must be an object")
    expected = evidence_instrument_identity(simulator_config)
    mismatched = [key for key, value in expected.items() if identity.get(key) != value]
    if mismatched:
        raise LookupError(f"condition_evidence_instrument mismatch for fields {sorted(mismatched)}")
    series_key = identity.get("series_key")
    if series_key is None:
        if mode == "harness_evidence":
            raise LookupError("harness_evidence queue message lacks instrument series key")
        return
    if simulator_config_hash is None:
        raise LookupError("instrument series key cannot be verified without simulator_config_hash")
    expected_series_key = evidence_instrument_series_key(simulator_config_hash, simulator_config)
    if series_key != expected_series_key:
        raise LookupError("condition_evidence_instrument series_key mismatch")


def _validate_resolved_evidence(
    msg: dict[str, Any],
    scenario: Scenario,
    simulator_config: SimulatorConfig,
    simulator_config_hash: str | None,
) -> None:
    """Rerun the shared contract over current DB content before resources."""

    report = validate_scenario_evidence(scenario, simulator_config)
    if not report.ok:
        summary = "; ".join(
            f"{violation.code}"
            + (f"[{violation.node_id}]" if violation.node_id is not None else "")
            + f": {violation.detail}"
            for violation in report.violations
        )
        raise LookupError(
            f"scenario {scenario.scenario_id!r} violates "
            f"{simulator_config.condition_evidence_mode}: {summary}"
        )
    _validate_queue_instrument_identity(msg, simulator_config, simulator_config_hash)


TrialRunner = Callable[[dict[str, Any]], Awaitable[TrialResult]]
GateRunner = Callable[[dict[str, Any], TrialResult], Awaitable[GateReport]]
ScoreRunner = Callable[[dict[str, Any], TrialResult], Awaitable[dict[str, Any]]]
ArtifactUploader = Callable[[dict[str, Any], TrialResult], Awaitable[dict[str, str]]]
Republisher = Callable[[dict[str, Any]], Awaitable[None]]


class TrialConsumer:
    """Processes one trial message end to end; pull loop below."""

    def __init__(
        self,
        store: TrialStore,
        governor: Governor,
        *,
        trial_runner: TrialRunner,
        gate_runner: GateRunner,
        score_runner: ScoreRunner | None = None,
        artifact_uploader: ArtifactUploader | None = None,
        republish: Republisher,
        governor_pool: str = "live_sessions",
        live_connection_pool: str | None = None,
        max_delivery_attempts: int = 5,
    ) -> None:
        self._store = store
        self._governor = governor
        self._trial_runner = trial_runner
        self._gate_runner = gate_runner
        self._score_runner = score_runner or self._minimal_score
        self._artifact_uploader = artifact_uploader
        self._republish = republish
        self._pool = governor_pool
        self._live_connection_pool = live_connection_pool
        self._max_delivery_attempts = max_delivery_attempts

    # ----------------------------------------------------------- message core

    @staticmethod
    def _skip_reason(row: dict[str, Any] | None) -> str | None:
        """Why a delivery for this row is an idempotent no-op (None = proceed)."""
        if row is None:
            return "row vanished"
        state = TrialState(row["state"])
        if state in TERMINAL_STATES:
            return f"already terminal ({state.value})"
        if state in _MID_PIPELINE_STATES:
            return f"mid-pipeline ({state.value}) under another execution"
        return None

    async def handle_message(self, msg: dict[str, Any]) -> str:
        """Process one trial message; returns ``"ack"`` or ``"nack"``."""
        trial_id = msg["trial_id"]
        row = await self._store.get_trial(trial_id)
        if row is None:
            logger.warning("trial %s: unknown trial id, dropping message", trial_id)
            return "ack"
        skip = self._skip_reason(row)
        if skip is not None:
            logger.info("trial %s: %s, idempotent skip", trial_id, skip)
            return "ack"

        try:
            async with AsyncExitStack() as capacity:
                if self._live_connection_pool is None:
                    # Backwards-compatible single-pool wiring: the pool is a
                    # Live-connection pool, so acquire the true leg count.
                    await capacity.enter_async_context(
                        self._governor.slot(
                            self._pool,
                            weight=live_connection_weight(msg),
                        )
                    )
                else:
                    # Production wiring keeps trial CPU concurrency separate
                    # from actual Vertex Live connection occupancy.
                    await capacity.enter_async_context(self._governor.slot(self._pool))
                    await capacity.enter_async_context(
                        self._governor.slot(
                            self._live_connection_pool,
                            weight=live_connection_weight(msg),
                        )
                    )
                # Idempotency guard: the slot wait can be long, and a
                # gate-rerun republish races redelivery of the original
                # message. Re-read the row right before claiming so a
                # duplicate delivery for a trial that already progressed
                # (terminal, or completed/validating under another
                # execution) becomes a no-op instead of a second execution.
                skip = self._skip_reason(await self._store.get_trial(trial_id))
                if skip is not None:
                    logger.info("trial %s: %s, idempotent skip", trial_id, skip)
                    return "ack"
                # Preserve honest lifecycle semantics while waiting for a
                # scarce Live slot: queued is waiting; running is executing.
                claimed_from = await self._store.claim_trial(trial_id)
                if claimed_from is None:
                    logger.info("trial %s: not claimable, idempotent skip", trial_id)
                    return "ack"
                result = await self._trial_runner(msg)

            await self._store.transition(
                trial_id,
                TrialState.RUNNING,
                TrialState.COMPLETED,
                end_reason=result.end_reason,
                artifacts=dict(result.artifacts),
                usage=dict(result.usage),
                resumed=bool(result.resumed),
            )
            await self._store.transition(trial_id, TrialState.COMPLETED, TrialState.VALIDATING)

            report = await self._gate_runner(msg, result)
            if report.verdict == "score":
                scores = await self._score_runner(msg, result)
                artifacts = dict(result.artifacts)
                if self._artifact_uploader is not None:
                    artifacts = await self._artifact_uploader(msg, result)
                await self._store.transition(
                    trial_id,
                    TrialState.VALIDATING,
                    TrialState.SCORED,
                    gate=report.to_dict(),
                    scores=scores,
                    artifacts=artifacts,
                )
                return "ack"

            # Gate failed: regenerate (fresh trial, same spec) or give up.
            row = await self._store.get_trial(trial_id)
            assert row is not None
            if next_action(row) == "requeue":
                await self._store.transition(
                    trial_id,
                    TrialState.VALIDATING,
                    TrialState.QUEUED,
                    rerun_count=row["rerun_count"] + 1,
                    gate=report.to_dict(),
                )
                await self._republish(msg)
                logger.info(
                    "trial %s: gate rerun (stage %s), requeued (rerun %d)",
                    trial_id,
                    report.stage,
                    row["rerun_count"] + 1,
                )
            else:
                await self._store.transition(
                    trial_id,
                    TrialState.VALIDATING,
                    TrialState.FAILED_INFRA,
                    gate=report.to_dict(),
                )
                logger.warning("trial %s: rerun cap hit, failed_infra", trial_id)
            return "ack"
        except Exception as exc:
            return await self._handle_failure(msg, trial_id, exc)

    async def _handle_failure(self, msg: dict[str, Any], trial_id: str, exc: Exception) -> str:
        """Failure path for one delivery; must never raise (serve-loop safety)."""
        delivery_attempt = int(msg.get("_delivery_attempt", 0) or 0)
        nonrecoverable = isinstance(exc, LookupError)
        exhausted = delivery_attempt >= self._max_delivery_attempts
        current = await self._store.get_trial(trial_id)
        current_state = TrialState(current["state"]) if current is not None else None
        if current is None or current_state in TERMINAL_STATES:
            # Another execution already finalized the row (duplicate-delivery
            # race); this message is obsolete — ack, never re-transition.
            logger.exception(
                "trial %s: execution failed but row is already %s; acking obsolete message",
                trial_id,
                current_state.value if current_state is not None else "gone",
            )
            return "ack"
        post_execution = current_state in _MID_PIPELINE_STATES
        if nonrecoverable or exhausted or post_execution:
            if nonrecoverable:
                end_reason = "nonrecoverable_configuration"
            elif exhausted:
                end_reason = "delivery_attempts_exhausted"
            else:
                # Honest label: the run itself succeeded but gating/scoring/
                # upload crashed — this is NOT delivery exhaustion.
                end_reason = "post_execution_failure"
            detail = f"{type(exc).__name__}: {exc}"[:2000]
            try:
                if current_state == TrialState.COMPLETED:
                    await self._store.transition(
                        trial_id, TrialState.COMPLETED, TrialState.VALIDATING
                    )
                    current_state = TrialState.VALIDATING
                await self._store.transition(
                    trial_id,
                    current_state or TrialState.RUNNING,
                    TrialState.FAILED_INFRA,
                    end_reason=end_reason,
                    gate={
                        "verdict": "failed_infra",
                        "stage": "execution",
                        "detail": detail,
                        "agent_failure": False,
                    },
                )
            except Exception:
                # The deciding CAS lost to a concurrent execution — that
                # execution owns the row now, so this message is obsolete.
                logger.exception(
                    "trial %s: failed_infra transition lost the CAS race; acking",
                    trial_id,
                )
                return "ack"
            logger.exception(
                "trial %s: execution failed terminally on delivery attempt %d; "
                "failed_infra (end_reason=%s)",
                trial_id,
                delivery_attempt,
                end_reason,
            )
            return "ack"

        # The message is about to be redelivered, so return the row to
        # queued instead of reporting a non-existent active execution.
        # Recovery itself can lose a CAS race with a concurrent execution;
        # that must never propagate into the serve loop.
        try:
            await self._store.transition(trial_id, TrialState.RUNNING, TrialState.QUEUED)
        except Exception:
            fresh = await self._store.get_trial(trial_id)
            fresh_state = TrialState(fresh["state"]) if fresh is not None else None
            if fresh is None or fresh_state in TERMINAL_STATES:
                logger.exception(
                    "trial %s: recovery failed and row is already %s; acking obsolete message",
                    trial_id,
                    fresh_state.value if fresh_state is not None else "gone",
                )
                return "ack"
            logger.exception(
                "trial %s: recovery transition failed (row in %s); nacking for redelivery",
                trial_id,
                fresh_state.value,
            )
            return "nack"
        logger.exception(
            "trial %s: crashed on delivery attempt %d, nacking for redelivery",
            trial_id,
            delivery_attempt,
        )
        return "nack"

    @staticmethod
    async def _minimal_score(_msg: dict[str, Any], result: TrialResult) -> dict[str, Any]:
        """Unit-test fallback; production always injects the complete scorer."""
        return {"task_completion": float(result.task_completion)}

    async def _handle_safely(self, payload: dict[str, Any] | None) -> str:
        """Serve-loop guard: per-message failures are contained, never raised.

        ``handle_message`` handles its own failure paths; this catches
        anything that still escapes (e.g. the store itself erroring inside
        the failure handler) so one bad message can never crash the pull
        loop for every other in-flight trial.
        """
        if payload is None:
            return "nack"
        try:
            return await self.handle_message(payload)
        except Exception:
            logger.exception(
                "trial %s: unhandled error escaped the message handler; nacking",
                payload.get("trial_id", "<missing>"),
            )
            return "nack"

    # -------------------------------------------------------------- pull loop

    async def consume(
        self,
        subscription_path: str,
        *,
        subscriber: Any = None,
        max_messages: int = 10,
        poll_timeout: float = 5.0,
        stop: asyncio.Event | None = None,
        idle_polls: int | None = None,
    ) -> int:
        """Unary-pull loop: pull → handle concurrently → ack / nack.

        Synchronous pulls run in a thread so the event loop keeps serving
        in-flight trials. ``idle_polls`` (N consecutive empty pulls) bounds
        the loop for tests/one-shot drains; ``stop`` for long-lived serving.
        Returns the number of messages acked.
        """
        from google.api_core.exceptions import DeadlineExceeded, RetryError
        from google.cloud import pubsub_v1

        subscriber = subscriber if subscriber is not None else pubsub_v1.SubscriberClient()
        acked = 0
        empty = 0
        while stop is None or not stop.is_set():
            try:
                response = await asyncio.to_thread(
                    subscriber.pull,
                    request={"subscription": subscription_path, "max_messages": max_messages},
                    timeout=poll_timeout,
                )
            except (DeadlineExceeded, RetryError):
                response = None
            received = list(response.received_messages) if response is not None else []
            if not received:
                empty += 1
                if idle_polls is not None and empty >= idle_polls:
                    break
                continue
            empty = 0

            payloads: list[dict[str, Any] | None] = []
            for received_message in received:
                try:
                    payload = json.loads(received_message.message.data.decode("utf-8"))
                    delivery_attempt = int(getattr(received_message, "delivery_attempt", 0) or 0)
                    if delivery_attempt:
                        payload["_delivery_attempt"] = delivery_attempt
                except Exception:
                    # Poison payload: nack toward the DLQ, never kill the loop.
                    logger.exception("undecodable trial message; nacking toward DLQ")
                    payload = None
                payloads.append(payload)
            outcomes = await asyncio.gather(*(self._handle_safely(p) for p in payloads))
            ack_ids = [r.ack_id for r, o in zip(received, outcomes, strict=True) if o == "ack"]
            nack_ids = [r.ack_id for r, o in zip(received, outcomes, strict=True) if o != "ack"]
            if ack_ids:
                await asyncio.to_thread(
                    subscriber.acknowledge,
                    request={"subscription": subscription_path, "ack_ids": ack_ids},
                )
                acked += len(ack_ids)
            if nack_ids:  # immediate redelivery: ack deadline to 0
                await asyncio.to_thread(
                    subscriber.modify_ack_deadline,
                    request={
                        "subscription": subscription_path,
                        "ack_ids": nack_ids,
                        "ack_deadline_seconds": 0,
                    },
                )
        return acked


# ------------------------------------------------------------- default wiring


async def _resolve(fn: Callable[[str], Any], arg: str) -> Any:
    """Call a resolver that may be sync (tests, in-memory demos) or async
    (DB-backed ``orchestrator.resolvers.DbResolvers``)."""
    result = fn(arg)
    return await result if inspect.isawaitable(result) else result


def default_trial_runner(
    *,
    scenario_resolver: Callable[[str], Scenario],
    config_resolver: Callable[[str], AgentConfig],
    toolset_factory: Callable[[Scenario], list[Any]],
    artifacts_root: str | Path,
    perturbation_resolver: Callable[[str], PerturbationSpec] | None = None,
    ignore_fields_factory: Callable[[Scenario], Iterable[str]] | None = None,
    live_client: Any = None,
    genai_client: Any = None,
    tts_client: Any = None,
    max_duration_ms: float = 600_000.0,
    simulator_live_enabled: bool | None = None,
) -> TrialRunner:
    """In-process worker glue: the orchestrator shells into TrialWorker.

    Resolvers may be sync or async (awaited when they return awaitables —
    the DB-backed production resolvers are async; test fakes stay sync).
    ``ignore_fields_factory`` supplies the per-domain hashing ignore
    patterns (e.g. ``eval_mocks.ignore_fields_for``). Real clients are
    built lazily from ADC when not injected (tests always inject fakes or
    replace the whole runner).
    """
    artifacts_root = Path(artifacts_root)

    def _clients() -> tuple[Any, Any]:
        nonlocal live_client, genai_client
        if live_client is None or genai_client is None:
            from google import genai  # deferred: needs ADC

            # Endpoint split (findings #9c): the Live API is regional while
            # text/TTS/brain models resolve on the global endpoint.
            live_region = os.environ.get(
                "LIVE_API_LOCATION",
                os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
            )
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            live_client = live_client or genai.Client(
                vertexai=True,
                project=project,
                location=live_region,
                http_options={
                    # Vertex Live doesn't consistently answer RFC websocket
                    # pings. Audio is continuously flowing, so protocol-level
                    # keepalive only causes false 1011 closures on long calls.
                    "async_client_args": {"ping_interval": None, "ping_timeout": None},
                },
            )
            genai_client = genai_client or genai.Client(
                vertexai=True,
                project=project,
                location="global",
            )
        return live_client, genai_client

    async def run_trial_task(msg: dict[str, Any]) -> TrialResult:
        raw_simulator_config = msg.get("simulator_config")
        simulator_config, actual_simulator_hash = _resolve_simulator_snapshot(msg)
        scenario = await _resolve(scenario_resolver, msg["scenario_id"])
        _validate_resolved_evidence(msg, scenario, simulator_config, actual_simulator_hash)

        backend = simulator_config.backend
        live_enabled = simulator_live_enabled
        if live_enabled is None:
            live_enabled = os.environ.get("SIMULATOR_LIVE_ENABLED", "0").lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        if backend == "gemini_live_native" and not live_enabled:
            raise LookupError("Gemini Live caller requested but SIMULATOR_LIVE_ENABLED is disabled")

        agent_config = await _resolve(config_resolver, msg["agent_config_id"])
        perturbation = None
        if msg.get("perturbation_id") and perturbation_resolver is not None:
            perturbation = await _resolve(perturbation_resolver, msg["perturbation_id"])
        live, brain = _clients()
        tts_profile_name = None
        if scenario.domain.startswith("zomato"):
            # §3 decision rule + B2 (v0.10): the natural style-prompted
            # Gemini-TTS profile is used EVERYWHERE on the zomato domain —
            # streamed synthesis prefill covers barge-in latency, so the flat
            # Chirp 3: HD realtime voice (and its TTS client) is retired.
            tts_profile_name = "hi-in-natural-f"
        # Per-execution scratch isolation (see execution_artifacts_dir):
        # concurrent executions of the same trial_id must never share files.
        artifacts_dir = execution_artifacts_dir(artifacts_root, msg["trial_id"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        spec_kwargs: dict[str, Any] = dict(
            trial_id=msg["trial_id"],
            scenario=scenario,
            agent_config=agent_config,
            artifacts_dir=artifacts_dir,
            perturbation=perturbation,
            trial_index=int(msg.get("trial_index", 0)),
            seed=int(msg.get("seed", 0)),
            tts_profile_name=tts_profile_name,
            max_duration_ms=max_duration_ms,
        )
        if raw_simulator_config is not None:
            fields = getattr(TrialSpec, "__dataclass_fields__", {})
            if "simulator_config" in fields:
                spec_kwargs["simulator_config"] = simulator_config
                if "simulator_config_hash" in fields:
                    spec_kwargs["simulator_config_hash"] = actual_simulator_hash
                if "condition_evidence_series_key" in fields:
                    identity = msg.get("condition_evidence_instrument")
                    spec_kwargs["condition_evidence_series_key"] = (
                        identity.get("series_key") if isinstance(identity, dict) else None
                    )
            elif backend == "gemini_live_native":
                raise LookupError("installed trial-worker lacks Gemini Live caller support")
        spec = TrialSpec(**spec_kwargs)
        return await TrialWorker().run(
            spec,
            live_client=live,
            genai_client=brain,
            toolset=toolset_factory(scenario),
            tts_client=tts_client,
            db_ignore_fields=(
                ignore_fields_factory(scenario) if ignore_fields_factory is not None else ()
            ),
        )

    return run_trial_task


def default_gate_runner(
    *,
    scenario_resolver: Callable[[str], Scenario],
    bf_judge: Any,
    usf_judge: Any,
    artifacts_root: str | Path,
) -> GateRunner:
    """Wire ``eval_gate.run_gate`` over the execution's local artifacts dir.

    The dir is derived from the execution's own ``TrialResult`` handle, not
    re-derived from ``trial_id`` — local scratch dirs carry a per-execution
    suffix so concurrent duplicate executions never share files.
    """
    artifacts_root = Path(artifacts_root)

    async def gate_task(msg: dict[str, Any], result: TrialResult) -> GateReport:
        handle = result.artifacts.get("trial_result")
        artifacts_dir = Path(handle).parent if handle else artifacts_root / msg["trial_id"]
        return await run_gate(
            artifacts_dir,
            await _resolve(scenario_resolver, msg["scenario_id"]),
            bf_judge=bf_judge,
            usf_judge=usf_judge,
        )

    return gate_task
