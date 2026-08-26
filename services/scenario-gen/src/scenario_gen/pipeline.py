"""Task 8.8 — pipeline glue: stages 1..8 with per-stage accounting.

``generate_pool`` runs the §6.1 flowchart end to end:

1. policy specification            (``policyspec.extract_policies``)
2. workflow graphing               (``policyspec.build_workflow_graph``)
3. joint generation per workflow   (``jointgen.generate_scenario``)
4. multi-intent composition        (``compose.compose_multi_intent``)
5. adversarial design              (``compose.design_adversarial``)
6. automated consistency checks    (``consistency.check_scenario``,
   max ``GenConfig.max_attempts`` generation attempts, then discard-with-reason)

Runtime-domain gate: when a domain resolves to a REGISTERED runtime toolset
in the ``eval_mocks`` registry (what trials actually execute via the
orchestrator's ``toolset_factory``), mock drafting is skipped and stages 6/8
replay + reconcile against the runtime mocks with the registry's
``db_ignore_fields`` — flows the runtime toolset cannot reproduce are
discarded with a logged reason. Unregistered domains keep the generated-mock
path unchanged.
7. human review studio             (Phase 10 UI; ``mark_reviewed`` is the hook)
8. frontier stress test            (``stress.stress_test``, real mock executor)

Counting convention: ``generated`` counts every scenario object produced
(regeneration attempts included); ``passed_consistency`` counts scenarios
entering the pool; ``discarded`` counts abandoned scenario slots (reasons in
``PoolReport.discards``); ``stress_passed`` counts pooled scenarios at least
one frontier model solved.

Review lifecycle (on ``Scenario.review``): the pipeline advances
``review.comments`` through ``generated -> checks_passed -> stress_passed``;
``review.status`` stays ``pending`` until a human calls :func:`mark_reviewed`
(approval itself is the Phase 10 UI).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval_mocks import MockTool
from eval_schemas import Scenario, ToolDef, UseCase

from .compose import _domain as _use_case_domain
from .compose import compose_multi_intent, design_adversarial
from .consistency import check_scenario, reconcile_ground_truth, resolve_runtime_toolset
from .intake import lint_tool_names
from .jointgen import generate_scenario
from .llm import DEFAULT_BRAIN_MODEL, DEFAULT_REVIEW_MODEL, GenerationError
from .mockgen import compile_mocks, draft_mocks
from .models import Discard, GenConfig, PoolReport, Workflow
from .policyspec import build_workflow_graph, extract_policies
from .stress import stress_test

#: review.comments lifecycle stages (status literals are owned by Phase 10).
STAGE_GENERATED = "generated"
STAGE_CHECKS_PASSED = "checks_passed"
STAGE_STRESS_PASSED = "stress_passed"

ScenarioSink = Callable[[Scenario], None]
ReportSink = Callable[[PoolReport], None]

logger = logging.getLogger(__name__)


@dataclass
class GenClients:
    """Injected google-genai clients: brain (generation) + review (review/stress)."""

    brain: Any
    review: Any = None

    def __post_init__(self) -> None:
        if self.review is None:
            self.review = self.brain


class PipelineError(RuntimeError):
    """A stage failed in a way that invalidates the whole run (e.g. mocks)."""


def mark_reviewed(scenario: Scenario, reviewer: str, approved: bool) -> Scenario:
    """Phase-10 hook: record a human review verdict on the scenario."""
    scenario.review.status = "approved" if approved else "rejected"
    scenario.review.reviewer = reviewer
    scenario.review.reviewed_at = datetime.now(UTC).isoformat()
    return scenario


def _tools_of(use_case: UseCase) -> list[ToolDef]:
    return use_case.agent_configs[0].tools if use_case.agent_configs else []


def _authoritative_toolset(
    scenario: Scenario, generated_toolset: list[MockTool], config: GenConfig
) -> tuple[list[MockTool], list[str]]:
    """Toolset + hashing ignore patterns the deterministic stages replay.

    Domain gate: when ``scenario.domain`` resolves to a REGISTERED runtime
    toolset (the same ``eval_mocks`` registry the orchestrator's
    ``toolset_factory`` uses at trial time), the runtime mocks are
    authoritative — ground truths are reconciled/checked/stress-tested
    against them, and the registry's ``db_ignore_fields`` (e.g.
    ``ZOMATO_IGNORE_FIELDS``) are honored exactly as the orchestrator does at
    scoring time. Unregistered domains keep the generated mocks and the
    run's configured ignore patterns unchanged.
    """
    runtime = resolve_runtime_toolset(scenario)
    if runtime is None:
        return generated_toolset, list(config.ignore_fields)
    runtime_toolset, registry_ignore = runtime
    return runtime_toolset, sorted(registry_ignore.union(config.ignore_fields))


def file_sinks(
    output_dir: str | Path,
) -> tuple[ScenarioSink, ReportSink, Callable[[str, str], Callable]]:
    """Default persistence: scenario JSONs + pool_report.json + transcripts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def scenario_sink(scenario: Scenario) -> None:
        path = out / f"{scenario.scenario_id}.json"
        path.write_text(scenario.model_dump_json(indent=2), encoding="utf-8")

    def report_sink(report: PoolReport) -> None:
        (out / "pool_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    def transcript_sink_for(scenario_id: str, kind: str = "stress"):
        def sink(model: str, transcript: list[dict[str, Any]]) -> str:
            tdir = out / "transcripts"
            tdir.mkdir(exist_ok=True)
            safe_model = model.replace("/", "_")
            path = tdir / f"{scenario_id}.{kind}.{safe_model}.json"
            path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
            return str(path)

        return sink

    return scenario_sink, report_sink, transcript_sink_for


async def generate_pool(
    clients: GenClients,
    use_case: UseCase,
    config: GenConfig,
    *,
    scenario_sink: ScenarioSink | None = None,
    report_sink: ReportSink | None = None,
) -> PoolReport:
    """Run stages 1..8 and return the per-stage accounting report."""
    brain_model = config.brain_model or DEFAULT_BRAIN_MODEL
    review_model = config.review_model or DEFAULT_REVIEW_MODEL
    tools = _tools_of(use_case)

    transcript_sink_for: Callable | None = None
    if scenario_sink is None and config.output_dir:
        scenario_sink, report_sink, transcript_sink_for = file_sinks(config.output_dir)

    report = PoolReport(use_case=use_case.use_case.name)
    report.lint_findings = lint_tool_names(tools)

    # -- stages 1-2: policy spec + workflow graph ------------------------------
    policy_spec = await extract_policies(clients.brain, use_case, model=brain_model)
    graph = await build_workflow_graph(clients.brain, use_case, tools, model=brain_model)
    report.policies = policy_spec.policies
    report.workflows = graph.workflows
    if not graph.workflows:
        raise PipelineError("workflow graphing produced no workflows; cannot generate")

    # -- mock executor generation (§6.2; REVIEW REQUIRED before trusting) ------
    # Skipped entirely when the use case's domain has a registered runtime
    # toolset: trials execute the hand-written runtime mocks, so drafting
    # (and later replaying) generated mocks would only reintroduce the
    # field-convention drift the domain gate exists to prevent.
    toolset: list[MockTool] = []
    if resolve_runtime_toolset({"domain": _use_case_domain(use_case)}) is None:
        report.mock_source = await draft_mocks(clients.brain, tools, graph, model=brain_model)
        # Declared ToolDef parameters win over invented draft schemas: executor
        # validation replays against the generated schema, so drift would
        # reject contract-valid expected calls.
        toolset = compile_mocks(report.mock_source, declared_tools=tools)

    pool: list[Scenario] = []

    # -- stage 3: joint generation of single-intent scenarios -----------------
    for i in range(config.n_single):
        workflow = graph.workflows[i % len(graph.workflows)]
        await _generate_single(
            clients, use_case, config, workflow, toolset, brain_model, i, pool, report
        )

    singles = [s for s in pool if s.intent_type == "single"]

    # -- stage 4: multi-intent composition -------------------------------------
    for j in range(config.n_multi):
        if len(singles) < 2:
            report.counts.discarded += 1
            report.discards.append(
                Discard(
                    scenario_id=f"multi-{j}",
                    reason="fewer than 2 consistency-passing single-intent scenarios",
                )
            )
            continue
        sources = singles[j % len(singles) :] + singles[: j % len(singles)]
        try:
            merged = await compose_multi_intent(
                clients.brain, sources, config.multi_k, model=brain_model
            )
        except (GenerationError, TimeoutError, ValueError) as exc:
            report.counts.discarded += 1
            report.discards.append(Discard(scenario_id=f"multi-{j}", reason=str(exc)))
            continue
        report.counts.generated += 1
        merged.review.comments = STAGE_GENERATED
        await _admit_or_discard(merged, toolset, config, pool, report)

    # -- stage 5: adversarial design --------------------------------------------
    for j in range(config.n_adversarial):
        if not policy_spec.policies:
            report.counts.discarded += 1
            report.discards.append(
                Discard(scenario_id=f"adversarial-{j}", reason="no policies extracted")
            )
            continue
        policy = policy_spec.policies[j % len(policy_spec.policies)]
        await _generate_adversarial(
            clients, use_case, config, policy, tools, toolset, review_model, j, pool, report
        )

    # -- stage 8: frontier stress test (stage 7 = Phase 10 review UI) ----------
    for scenario in pool:
        sink = transcript_sink_for(scenario.scenario_id) if transcript_sink_for else None
        stress_toolset, stress_ignore = _authoritative_toolset(scenario, toolset, config)
        result = await stress_test(
            clients.review,
            scenario,
            stress_toolset,
            models=config.stress_models,
            ignore_fields=stress_ignore,
            transcript_sink=sink,
        )
        scenario.review.stress_test = result
        report.stress_results[scenario.scenario_id] = result.model_dump()
        if result.passed:
            scenario.review.comments = STAGE_STRESS_PASSED
            report.counts.stress_passed += 1

    # -- persistence ------------------------------------------------------------
    report.scenario_ids = [s.scenario_id for s in pool]
    if scenario_sink is not None:
        for scenario in pool:
            scenario_sink(scenario)
    if report_sink is not None:
        report_sink(report)
    return report


async def _generate_single(
    clients: GenClients,
    use_case: UseCase,
    config: GenConfig,
    workflow: Workflow,
    toolset: list[MockTool],
    brain_model: str,
    index: int,
    pool: list[Scenario],
    report: PoolReport,
) -> None:
    """Stage 3+6 for one scenario slot: generate, check, regenerate, discard."""
    last_reason = "no generation attempt succeeded"
    validation_feedback: str | None = None
    for attempt in range(config.max_attempts):
        seed = config.seed + index * 100 + attempt
        try:
            scenario = await generate_scenario(
                clients.brain,
                use_case,
                workflow,
                entity_stress=config.entity_stress,
                seed=seed,
                tools=_tools_of(use_case),
                validation_feedback=validation_feedback,
                model=brain_model,
            )
        except (GenerationError, TimeoutError) as exc:
            last_reason = f"generation failed (attempt {attempt + 1}): {exc}"
            continue
        report.counts.generated += 1
        scenario.review.comments = STAGE_GENERATED
        stage_toolset, stage_ignore = _authoritative_toolset(scenario, toolset, config)
        await reconcile_ground_truth(
            scenario,
            stage_toolset,
            ignore_fields=stage_ignore,
        )
        check = await check_scenario(
            scenario,
            stage_toolset,
            ignore_fields=stage_ignore,
            require_harness_evidence=True,
        )
        if check.passed:
            scenario.review.comments = STAGE_CHECKS_PASSED
            report.counts.passed_consistency += 1
            pool.append(scenario)
            return
        last_reason = f"consistency violations after {attempt + 1} attempt(s): " + "; ".join(
            v.detail for v in check.violations
        )
        validation_feedback = last_reason
    report.counts.discarded += 1
    discard_id = f"{workflow.name}-slot-{index}"
    logger.warning("discarding scenario slot %s: %s", discard_id, last_reason)
    report.discards.append(Discard(scenario_id=discard_id, reason=last_reason))


async def _generate_adversarial(
    clients: GenClients,
    use_case: UseCase,
    config: GenConfig,
    policy: Policy,
    tools: list[ToolDef],
    toolset: list[MockTool],
    review_model: str,
    index: int,
    pool: list[Scenario],
    report: PoolReport,
) -> None:
    """Stage 5+6 for one adversarial slot: design, check, retry, discard."""
    last_reason = "no generation attempt succeeded"
    validation_feedback: str | None = None
    for attempt in range(config.max_attempts):
        try:
            design = await design_adversarial(
                clients.review,
                use_case,
                policy,
                tools,
                validation_feedback=validation_feedback,
                model=review_model,
            )
        except (GenerationError, TimeoutError) as exc:
            last_reason = f"generation failed (attempt {attempt + 1}): {exc}"
            continue
        report.counts.generated += 1
        design.scenario.review.comments = STAGE_GENERATED
        report.violation_checks[design.scenario.scenario_id] = design.violation_check
        stage_toolset, stage_ignore = _authoritative_toolset(design.scenario, toolset, config)
        check = await check_scenario(
            design.scenario,
            stage_toolset,
            ignore_fields=stage_ignore,
            require_harness_evidence=True,
        )
        if check.passed:
            design.scenario.review.comments = STAGE_CHECKS_PASSED
            report.counts.passed_consistency += 1
            pool.append(design.scenario)
            return
        last_reason = f"consistency violations after {attempt + 1} attempt(s): " + "; ".join(
            v.detail for v in check.violations
        )
        validation_feedback = last_reason
    report.counts.discarded += 1
    discard_id = f"{_use_case_domain(use_case)}-adversarial-{policy.policy_id}"
    logger.warning("discarding adversarial slot %s: %s", discard_id, last_reason)
    report.discards.append(Discard(scenario_id=discard_id, reason=last_reason))


async def _admit_or_discard(
    scenario: Scenario,
    toolset: list[MockTool],
    config: GenConfig,
    pool: list[Scenario],
    report: PoolReport,
) -> None:
    """Stage 6 for composed/adversarial scenarios (single attempt)."""
    stage_toolset, stage_ignore = _authoritative_toolset(scenario, toolset, config)
    if scenario.intent_type != "adversarial":
        await reconcile_ground_truth(
            scenario,
            stage_toolset,
            ignore_fields=stage_ignore,
        )
    check = await check_scenario(
        scenario,
        stage_toolset,
        ignore_fields=stage_ignore,
        require_harness_evidence=True,
    )
    if check.passed:
        scenario.review.comments = STAGE_CHECKS_PASSED
        report.counts.passed_consistency += 1
        pool.append(scenario)
        return
    report.counts.discarded += 1
    reason = "consistency violations: " + "; ".join(v.detail for v in check.violations)
    logger.warning("discarding scenario %s: %s", scenario.scenario_id, reason)
    report.discards.append(Discard(scenario_id=scenario.scenario_id, reason=reason))
