"""API test fixtures: sqlite store + a seeded 2-config × 3-scenario × k=3 run.

Known score patterns (hand-computed expectations, used across test modules):

Clean condition, EVA-A passes per scenario:
    cfgA  s1=[1,1,1]  s2=[1,0,1]  s3=[0,0,0]
        pass@1 = 5/9, pass@k = 2/3, pass^3 = (1 + (2/3)^3 + 0)/3 = 35/81,
        gap = 2/3 - 35/81 = 19/81
    cfgB  all pass -> 1.0 / 1.0 / 1.0, gap 0

Failure mechanics matter for the recompute test:
    - cfgA s2 trial #1 fails via task_completion = 0.0 (stays failed under
      any faithfulness override)
    - cfgA s3 fails ONLY via faithfulness = 0.4 (< default tau 0.5); with an
      override tau = 0.3 those flip to pass:
        cfgA clean becomes s1=[1,1,1] s2=[1,0,1] s3=[1,1,1]
        pass@1 = 8/9, pass@k = 1, pass^3 = (1 + 8/27 + 1)/3 = 62/81

"noise" condition (k=3): cfgA all fail (task=0), cfgB all pass.
    cfgA:eva_a:noise paired deltas vs clean: [-1, -2/3, 0] -> mean -5/9
EVA-X passes everywhere (all experience scores 1.0).
"""

from __future__ import annotations

from typing import Any

import api.db_ext  # noqa: F401  (registers the scenarios table before init_db)
import pytest
import pytest_asyncio
from api import create_app
from api.db_ext import ApiStore
from eval_schemas import AgentConfig, Run, Scenario, ScenarioReview
from orchestrator import TrialStore, init_db, plan_trials
from sqlalchemy.ext.asyncio import create_async_engine

RUN_ID = "run-api"


def passing_scores(**overrides: float) -> dict[str, Any]:
    scores: dict[str, Any] = {
        "task_completion": 1.0,
        "faithfulness": 0.8,
        "speech_fidelity": 1.0,
        "turn_taking": 1.0,
        "progression": 1.0,
        "conciseness": 1.0,
        "rationales": {"faithfulness": "fully grounded in tool results"},
    }
    scores.update(overrides)
    return scores


def scores_for(config_id: str, scenario_id: str, condition: str, idx: int) -> dict[str, Any]:
    if config_id == "cfgB":
        return passing_scores()
    if condition == "noise":
        return passing_scores(task_completion=0.0)
    if scenario_id == "s2" and idx == 1:
        return passing_scores(task_completion=0.0)
    if scenario_id == "s3":
        return passing_scores(faithfulness=0.4)
    return passing_scores()


def sample_api_run(run_id: str = RUN_ID) -> Run:
    return Run(
        run_id=run_id,
        agent_config_ids=["cfgA", "cfgB"],
        scenario_set=["s1", "s2", "s3"],
        perturbations=["noise"],
        k_clean=3,
        k_perturbed=3,
    )


def typed_speech_scenario_payload(scenario_id: str = "typed-speech") -> dict[str, Any]:
    """Small valid harness-evidence scenario for API boundary tests."""

    return {
        "scenario_id": scenario_id,
        "domain": "zomato-rider-support",
        "intent_type": "single",
        "user_goal": "Get help with a delivery",
        "persona_id": "patient",
        "decision_tree": [
            {
                "node_id": "ask-rider-id",
                "condition": "Agent asks for the rider identifier",
                "action": "Reveal rider id RID-123",
                "evidence_kind": "speech_prompt",
                "required_agent_speech": [
                    {
                        "predicate_id": "ask-rider-id-v1",
                        "required_concepts": [
                            {
                                "concept_id": "rider",
                                "variants": [
                                    {"variant_id": "en-rider", "text": "rider"},
                                    {"variant_id": "hi-rider", "text": "राइडर"},
                                ],
                            },
                            {
                                "concept_id": "identifier",
                                "variants": [
                                    {"variant_id": "en-id", "text": "id"},
                                    {"variant_id": "hi-id", "text": "आईडी"},
                                ],
                            },
                        ],
                        "negation_cues": ["not", "नहीं"],
                    }
                ],
            }
        ],
        "entities": [{"type": "rider_id", "value": "RID-123"}],
    }


async def seed_run(store: TrialStore, run_id: str = RUN_ID) -> tuple[Run, list[dict[str, Any]]]:
    """Create the run and drive all 36 trials to ``scored`` with the
    known score patterns (via the real TrialStore state machine)."""
    run = sample_api_run(run_id)
    msgs = plan_trials(run)
    await store.create_run(run, msgs)
    for m in msgs:
        tid = m["trial_id"]
        condition = m["perturbation_id"] or "clean"
        await store.transition(tid, "queued", "running")
        await store.transition(
            tid,
            "running",
            "completed",
            end_reason="goal_resolved",
            artifacts={
                "user_wav": f"artifacts/{tid}/user.wav",
                "agent_wav": f"artifacts/{tid}/agent.wav",
                "audit_log": f"artifacts/{tid}/audit_log.jsonl",
                "bus_events": f"artifacts/{tid}/bus_events.jsonl",
                "final_db": f"artifacts/{tid}/final_db.json",
            },
            usage={"input_tokens": 1000, "output_tokens": 400, "cost_usd": 0.01},
        )
        await store.transition(tid, "completed", "validating")
        await store.transition(
            tid,
            "validating",
            "scored",
            scores=scores_for(m["agent_config_id"], m["scenario_id"], condition, m["trial_index"]),
            gate={"verdict": "score", "stage": None, "detail": "", "agent_failure": False},
        )
    return run, msgs


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "api.db"


@pytest_asyncio.fixture
async def store(db_path) -> TrialStore:
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    yield TrialStore(engine)
    await engine.dispose()


@pytest_asyncio.fixture
async def stored_configs(store) -> list[AgentConfig]:
    configs = [
        AgentConfig(
            config_id=config_id,
            system_instruction=f"Instruction for {config_id}",
            voice="Kore",
            language="en-US",
            tools=[],
        )
        for config_id in ("cfgA", "cfgB")
    ]
    await ApiStore(store.engine).upsert_agent_configs(configs)
    return configs


@pytest_asyncio.fixture
async def stored_scenarios(store) -> list[Scenario]:
    scenarios = [
        Scenario(
            scenario_id=scenario_id,
            domain="zomato-rider-support",
            intent_type="single",
            user_goal=f"Resolve Zomato rider issue {scenario_id}",
            persona_id="persona-test",
            review=ScenarioReview(status="approved", reviewer="test"),
        )
        for scenario_id in ("s1", "s2", "s3")
    ]
    api_store = ApiStore(store.engine)
    for scenario in scenarios:
        await api_store.upsert_scenario(scenario)
    return scenarios


@pytest_asyncio.fixture
async def seeded(store) -> tuple[Run, list[dict[str, Any]]]:
    return await seed_run(store)


@pytest.fixture
def launched_msgs() -> list[list[dict[str, Any]]]:
    return []


@pytest.fixture
def app(store, launched_msgs):
    return create_app(store=store, launch=launched_msgs.append, poll_interval=0.05)


@pytest_asyncio.fixture
async def client(app):
    import httpx

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
