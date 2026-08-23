"""Cloud Run entrypoint: ``python -m orchestrator``.

Wires OrchestratorSettings → TrialStore/Governor/TrialConsumer and runs the
pull loop until SIGTERM (Cloud Run's stop signal).

Resolver wiring
---------------
``default_trial_runner`` resolves scenarios/configs/toolsets strictly through
injected callables. By default they are DB-backed (production wiring):
scenarios and agent configs come from the shared ``scenarios`` /
``agent_configs`` tables via :class:`orchestrator.resolvers.DbResolvers`
(sync OR async resolvers are supported — the runner awaits awaitables),
perturbations from the built-in preset registry, and toolsets from the
``eval_mocks`` Zomato domain registry.

``ORCH_RESOLVER_MODULE`` still overrides everything with a module exposing::

    scenario_resolver(scenario_id) -> Scenario            # may be async
    config_resolver(agent_config_id) -> AgentConfig       # may be async
    toolset_factory(scenario) -> list[MockTool]
    perturbation_resolver(perturbation_id) -> PerturbationSpec   # optional
    ignore_fields_factory(scenario) -> Iterable[str]             # optional

Gate judges are built from ``eval_judges`` factories on a global-endpoint
client (spec §16 #9c).
"""

from __future__ import annotations

import asyncio
import http.server
import importlib
import logging
import os
import signal
import threading

from .config import OrchestratorSettings
from .consumer import TrialConsumer, default_gate_runner, default_trial_runner
from .db import TrialStore, init_db
from .fanout import publish_trials
from .governor import governor_from_env
from .scoring import GcsArtifactUploader, default_score_runner

logger = logging.getLogger("orchestrator")


def _load_resolvers(store: TrialStore):
    """(scenario_resolver, config_resolver, toolset_factory,
    perturbation_resolver, ignore_fields_factory) — DB-backed defaults,
    overridable via ``ORCH_RESOLVER_MODULE``."""
    module_name = os.environ.get("ORCH_RESOLVER_MODULE")
    if module_name:
        mod = importlib.import_module(module_name)
        return (
            mod.scenario_resolver,
            mod.config_resolver,
            mod.toolset_factory,
            getattr(mod, "perturbation_resolver", None),
            getattr(mod, "ignore_fields_factory", None),
        )
    # Production wiring: scenarios/configs from the shared DB tables,
    # toolsets from the eval_mocks domain registry, perturbations from the
    # built-in preset registry.
    from eval_mocks import ignore_fields_for, toolset_for

    from .resolvers import DbResolvers

    resolvers = DbResolvers(store.engine)
    return (
        resolvers.scenario_resolver,
        resolvers.config_resolver,
        toolset_for,
        resolvers.perturbation_resolver,
        ignore_fields_for,
    )


def _start_health_listener() -> None:
    """Cloud Run services must accept connections on $PORT; the orchestrator
    is a pull loop, so serve a trivial 200 for startup/liveness probes."""
    port = int(os.environ.get("PORT", "8080"))

    class _Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib API)
            self.send_response(200)
            self.send_header("content-type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:  # quiet probes
            pass

    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), _Health)
    threading.Thread(target=server.serve_forever, name="health", daemon=True).start()


async def serve() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    _start_health_listener()
    settings = OrchestratorSettings()
    store = TrialStore.from_url(settings.effective_database_url)
    await init_db(store.engine)
    governor = governor_from_env()

    (
        scenario_resolver,
        config_resolver,
        toolset_factory,
        perturbation_resolver,
        ignore_fields_factory,
    ) = _load_resolvers(store)
    artifacts_root = os.environ.get("ARTIFACTS_ROOT", "/tmp/artifacts")

    trial_runner = default_trial_runner(
        scenario_resolver=scenario_resolver,
        config_resolver=config_resolver,
        toolset_factory=toolset_factory,
        perturbation_resolver=perturbation_resolver,
        ignore_fields_factory=ignore_fields_factory,
        artifacts_root=artifacts_root,
        simulator_live_enabled=settings.simulator_live_enabled,
    )

    from eval_judges import judges as judge_factories  # deferred: needs ADC
    from google import genai

    judge_client = genai.Client(vertexai=True, project=settings.project, location="global")
    gate_runner = default_gate_runner(
        scenario_resolver=scenario_resolver,
        bf_judge=judge_factories.behavioral_fidelity(judge_client),
        usf_judge=judge_factories.user_speech_fidelity(judge_client),
        artifacts_root=artifacts_root,
    )
    score_runner = default_score_runner(
        scenario_resolver=scenario_resolver,
        config_resolver=config_resolver,
        faithfulness_judge=judge_factories.faithfulness(judge_client),
        speech_fidelity_judge=judge_factories.speech_fidelity_agent(judge_client),
        progression_judge=judge_factories.conversation_progression(judge_client),
        conciseness_judge=judge_factories.conciseness(judge_client),
        artifacts_root=artifacts_root,
    )
    bucket = os.environ.get("ARTIFACTS_BUCKET")
    artifact_uploader = GcsArtifactUploader(bucket, artifacts_root) if bucket else None

    async def republish(msg: dict) -> None:
        # NOTE: keyword-only signature — the old positional topic_path call
        # raised TypeError on every gate-rerun republish.
        publish_trials([msg], project=settings.project, topic_id=settings.trials_topic)

    consumer = TrialConsumer(
        store,
        governor,
        trial_runner=trial_runner,
        gate_runner=gate_runner,
        score_runner=score_runner,
        artifact_uploader=artifact_uploader,
        republish=republish,
        governor_pool="trials",
        live_connection_pool="live_sessions",
    )

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    logger.info("orchestrator serving on %s", settings.subscription_path)
    acked = await consumer.consume(settings.subscription_path, stop=stop)
    logger.info("orchestrator stopped after %d acked messages", acked)


def main() -> None:
    asyncio.run(serve())


if __name__ == "__main__":
    main()
