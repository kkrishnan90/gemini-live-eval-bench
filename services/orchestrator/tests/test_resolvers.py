"""Awaitable-resolver support in the default runners + perturbation presets."""

from __future__ import annotations

from typing import Any

import orchestrator.consumer as consumer_mod
import pytest
from eval_mocks.airline import airline_toolset, scenario_simple_rebook
from eval_schemas import AgentConfig, PerturbationSpec
from orch_fixtures import make_trial_result
from orchestrator import default_trial_runner
from orchestrator.resolvers import BUILTIN_PERTURBATIONS, resolve_perturbation


class FakeWorker:
    """Captures the TrialWorker.run call the default runner makes."""

    captured: list[dict[str, Any]] = []

    async def run(
        self, spec, *, live_client, genai_client, toolset, tts_client=None, db_ignore_fields=()
    ):
        FakeWorker.captured.append(
            {"spec": spec, "toolset": toolset, "db_ignore_fields": db_ignore_fields}
        )
        return make_trial_result(spec.trial_id)


@pytest.fixture
def fake_worker(monkeypatch):
    FakeWorker.captured = []
    monkeypatch.setattr(consumer_mod, "TrialWorker", FakeWorker)
    return FakeWorker


def _msg(perturbation_id: str | None = "noise") -> dict[str, Any]:
    return {
        "trial_id": "t-abc",
        "run_id": "run-1",
        "scenario_id": "airline-rebook-simple-001",
        "agent_config_id": "cfgA",
        "perturbation_id": perturbation_id,
        "trial_index": 0,
    }


CONFIG = AgentConfig(config_id="cfgA", system_instruction="be helpful")


async def test_default_trial_runner_awaits_async_resolvers(tmp_path, fake_worker):
    scenario = scenario_simple_rebook()

    async def scenario_resolver(scenario_id: str):
        assert scenario_id == scenario.scenario_id
        return scenario

    async def config_resolver(config_id: str):
        return CONFIG

    async def perturbation_resolver(perturbation_id: str):
        return resolve_perturbation(perturbation_id)

    runner = default_trial_runner(
        scenario_resolver=scenario_resolver,
        config_resolver=config_resolver,
        toolset_factory=lambda _s: airline_toolset(),
        perturbation_resolver=perturbation_resolver,
        ignore_fields_factory=lambda _s: frozenset({"bookings.*.updated_at"}),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )
    result = await runner(_msg("noise"))
    assert result.trial_id == "t-abc"
    call = fake_worker.captured[-1]
    assert call["spec"].scenario == scenario
    assert call["spec"].agent_config == CONFIG
    assert call["spec"].perturbation.id == "noise-cafe-10db"
    assert call["db_ignore_fields"] == frozenset({"bookings.*.updated_at"})
    assert {t.name for t in call["toolset"]} == {
        "lookup_booking",
        "verify_identity",
        "rebook_flight",
        "send_confirmation",
    }


async def test_default_trial_runner_keeps_sync_resolvers(tmp_path, fake_worker):
    scenario = scenario_simple_rebook()
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        perturbation_resolver=resolve_perturbation,
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )
    result = await runner(_msg(perturbation_id=None))
    assert result.trial_id == "t-abc"
    call = fake_worker.captured[-1]
    assert call["spec"].perturbation is None
    assert call["db_ignore_fields"] == ()  # no factory injected


async def test_default_runner_isolates_artifact_dirs_per_execution(tmp_path, fake_worker):
    """Two executions of the SAME trial_id get distinct scratch dirs, so a
    redelivery racing a rerun republish can never truncate the other
    execution's agent.wav (per-execution suffix; GCS layout unchanged)."""
    scenario = scenario_simple_rebook()
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )
    await runner(_msg(perturbation_id=None))
    await runner(_msg(perturbation_id=None))
    d1, d2 = (call["spec"].artifacts_dir for call in fake_worker.captured[-2:])
    assert d1 != d2
    assert d1.parent == d2.parent == tmp_path
    assert d1.name.startswith("t-abc--") and d2.name.startswith("t-abc--")
    assert d1.is_dir() and d2.is_dir()


def test_builtin_perturbation_registry_shape():
    assert set(BUILTIN_PERTURBATIONS) == {
        "noise",
        "noise-cafe-10db",
        "telephony",
        "telephony-mulaw",
        "combined",
        "combined-cafe10-mulaw",
        "bargein",
        "bargein-p1",
        "traffic",
        "noise-traffic-in-10db",
        "crowd",
        "noise-crowd-10db",
        "bargein-early",
    }
    combined = resolve_perturbation("combined")
    assert isinstance(combined, PerturbationSpec)
    assert combined.noise.bed == "cafe" and combined.degradation.mulaw_8k is True
    # Copies: mutating a resolved spec never leaks into the registry.
    combined.noise.snr_db = 0.0
    assert resolve_perturbation("combined").noise.snr_db == 10.0


async def test_zomato_caller_voice_selection(tmp_path, fake_worker):
    """§3 decision rule: the Zomato caller uses the natural Gemini-TTS
    profile by default; barge-in conditions keep the Chirp realtime profile
    (they need audio before full-utterance synthesis completes)."""
    scenario = scenario_simple_rebook().model_copy(update={"domain": "zomato-rider-support"})
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        perturbation_resolver=resolve_perturbation,
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
        tts_client=object(),
    )
    await runner(_msg(perturbation_id=None))
    assert fake_worker.captured[-1]["spec"].tts_profile_name == "hi-in-natural-f"
    await runner(_msg("bargein"))
    assert fake_worker.captured[-1]["spec"].tts_profile_name == "hi-in-realtime-f"
    await runner(_msg("noise"))
    assert fake_worker.captured[-1]["spec"].tts_profile_name == "hi-in-natural-f"


def test_new_perturbation_presets_resolve():
    """Indian-traffic and crowd noise beds + the early (mid-generation)
    barge-in variant resolve by alias and full id."""
    traffic = resolve_perturbation("noise-traffic-in-10db")
    assert traffic is not None and traffic.noise is not None
    assert traffic.noise.bed == "traffic-india" and traffic.noise.snr_db == 10.0
    crowd = resolve_perturbation("crowd")
    assert crowd is not None and crowd.noise is not None
    assert crowd.noise.bed == "crowd-chatter"
    early = resolve_perturbation("bargein-early")
    assert early is not None and early.barge_in is not None
    assert early.barge_in.prob == 1.0
    # the whole point: earlier than bargein-p1, inside the generation window
    assert early.barge_in.max_frac <= 0.25
