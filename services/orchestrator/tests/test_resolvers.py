"""Awaitable-resolver support in the default runners + perturbation presets."""

from __future__ import annotations

import hashlib
import json
import sys
from typing import Any

import orchestrator.consumer as consumer_mod
import pytest
from eval_evidence import evidence_instrument_identity, evidence_instrument_series_key
from eval_mocks.airline import airline_toolset, scenario_simple_rebook
from eval_schemas import (
    AgentConfig,
    DecisionNode,
    PerturbationSpec,
    Scenario,
    SimulatorConfig,
    SimulatorFeatureFlags,
)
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


def _harness_config() -> SimulatorConfig:
    return SimulatorConfig(
        condition_evidence_mode="harness_evidence",
        evidence_contract_version="harness-evidence-v1",
    )


def _valid_harness_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "scenario_id": "typed-speech",
            "domain": "airline",
            "intent_type": "single",
            "user_goal": "Provide the booking identifier",
            "persona_id": "patient",
            "decision_tree": [
                {
                    "node_id": "ask-booking-id",
                    "condition": "Agent asks for the booking identifier",
                    "action": "Caller reveals the booking identifier",
                    "evidence_kind": "speech_prompt",
                    "required_agent_speech": [
                        {
                            "predicate_id": "ask-booking-id-v1",
                            "required_concepts": [
                                {
                                    "concept_id": "booking",
                                    "variants": [{"variant_id": "en-booking", "text": "booking"}],
                                },
                                {
                                    "concept_id": "identifier",
                                    "variants": [{"variant_id": "en-id", "text": "id"}],
                                },
                            ],
                            "negation_cues": ["not", "cannot"],
                        }
                    ],
                }
            ],
        }
    )


def _snapshot_message(
    config: SimulatorConfig,
    *,
    identity: dict[str, object] | None = None,
) -> dict[str, Any]:
    snapshot = config.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    message = {**_msg(perturbation_id=None), "simulator_config": snapshot}
    message["simulator_config_hash"] = digest
    if identity is not None:
        bound_identity = dict(identity)
        bound_identity.setdefault("series_key", evidence_instrument_series_key(digest, config))
        message["condition_evidence_instrument"] = bound_identity
    return message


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
    assert call["spec"].perturbation.id == "noise-cafe-6db"  # C1 alias flip
    assert call["spec"].perturbation.noise.snr_db == 6.0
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
        "bargein-natural",
        "bargein-natural-p20",
        "echo",
        "echo-handset-28db",
        # D-SNR realistic ladder (aliases == full ids for these presets)
        "noise-cafe-6db",
        "noise-street-4db",
        "noise-traffic-in-4db",
        "noise-crowd-3db",
    }
    combined = resolve_perturbation("combined")
    assert isinstance(combined, PerturbationSpec)
    assert combined.noise.bed == "cafe" and combined.degradation.mulaw_8k is True
    # Copies: mutating a resolved spec never leaks into the registry.
    combined.noise.snr_db = 0.0
    assert resolve_perturbation("combined").noise.snr_db == 10.0


async def test_zomato_caller_voice_selection(tmp_path, fake_worker):
    """§3 decision rule + B2 (v0.10): the Zomato caller uses the natural
    Gemini-TTS profile for EVERY condition — streamed synthesis prefill
    covers barge-in latency, so the Chirp realtime branch is gone."""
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
    assert fake_worker.captured[-1]["spec"].tts_profile_name == "hi-in-natural-f"
    await runner(_msg("noise"))
    assert fake_worker.captured[-1]["spec"].tts_profile_name == "hi-in-natural-f"


async def test_zomato_barge_in_never_builds_chirp3_client(tmp_path, fake_worker, monkeypatch):
    """B2: the zomato barge-in path must not import or construct the Cloud
    TTS client at all (poisoning sys.modules makes any such import raise)."""
    monkeypatch.setitem(sys.modules, "google.cloud.texttospeech", None)
    scenario = scenario_simple_rebook().model_copy(update={"domain": "zomato-food-ordering"})
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        perturbation_resolver=resolve_perturbation,
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
        # no tts_client injected — the old code would have tried to build one
    )
    await runner(_msg("bargein"))
    call = fake_worker.captured[-1]
    assert call["spec"].tts_profile_name == "hi-in-natural-f"
    assert call["spec"].perturbation.barge_in is not None  # really a barge-in run


async def test_live_caller_is_rejected_before_client_or_worker_when_feature_disabled(
    tmp_path, fake_worker
):
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        artifacts_root=tmp_path,
        simulator_live_enabled=False,
    )
    with pytest.raises(LookupError, match="SIMULATOR_LIVE_ENABLED"):
        await runner(
            {
                **_snapshot_message(
                    SimulatorConfig(
                        backend="gemini_live_native",
                        simulator_release="vertex-live-native-v1",
                        condition_evidence_mode="model_claim_experimental",
                        evidence_contract_version="model-claim-v1",
                        feature_flags=SimulatorFeatureFlags(live_native_enabled=True),
                    )
                )
            }
        )
    assert fake_worker.captured == []


async def test_queue_simulator_snapshot_hash_is_verified(tmp_path, fake_worker):
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )
    with pytest.raises(LookupError, match="simulator_config_hash"):
        await runner(
            {
                **_msg(),
                "simulator_config": {"backend": "gemini_tts"},
                "simulator_config_hash": "tampered",
            }
        )
    assert fake_worker.captured == []


async def test_live_simulator_snapshot_is_resolved_into_trial_spec(tmp_path, fake_worker):
    simulator = SimulatorConfig(
        backend="gemini_live_native",
        simulator_release="vertex-live-native-v1",
        condition_evidence_mode="model_claim_experimental",
        evidence_contract_version="model-claim-v1",
        feature_flags=SimulatorFeatureFlags(live_native_enabled=True),
    )
    snapshot = simulator.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _s: airline_toolset(),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
        simulator_live_enabled=True,
    )
    await runner(
        {
            **_msg(),
            "simulator_config": snapshot,
            "simulator_config_hash": digest,
        }
    )
    spec = fake_worker.captured[-1]["spec"]
    assert spec.simulator_config == simulator
    assert spec.simulator_config_hash == digest


async def test_consumer_rejects_legacy_harness_before_any_runtime_side_effect(
    tmp_path, fake_worker, monkeypatch
):
    config = _harness_config()
    monkeypatch.setitem(sys.modules, "google.genai", None)
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: (_ for _ in ()).throw(
            AssertionError("config resolver called")
        ),
        toolset_factory=lambda _scenario: (_ for _ in ()).throw(AssertionError("toolset created")),
        artifacts_root=tmp_path,
    )

    with pytest.raises(LookupError, match="legacy_scenario_in_harness"):
        await runner(_snapshot_message(config, identity=evidence_instrument_identity(config)))

    assert fake_worker.captured == []
    assert list(tmp_path.iterdir()) == []


async def test_consumer_revalidates_fresh_partially_typed_scenario(tmp_path, fake_worker):
    config = _harness_config()
    scenario = _valid_harness_scenario()
    scenario.decision_tree.append(
        DecisionNode(
            node_id="db-edited-legacy-node",
            condition="Unreviewed DB edit",
            action="Caller continues",
        )
    )
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: (_ for _ in ()).throw(
            AssertionError("config resolver called")
        ),
        toolset_factory=lambda _scenario: [],
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )

    with pytest.raises(LookupError, match="db-edited-legacy-node"):
        await runner(_snapshot_message(config, identity=evidence_instrument_identity(config)))

    assert fake_worker.captured == []
    assert list(tmp_path.iterdir()) == []


async def test_harness_queue_requires_exact_instrument_identity(tmp_path, fake_worker):
    config = _harness_config()
    base = _snapshot_message(config)
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: _valid_harness_scenario(),
        config_resolver=lambda _cid: (_ for _ in ()).throw(
            AssertionError("config resolver called")
        ),
        toolset_factory=lambda _scenario: [],
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )

    without_hash = {key: value for key, value in base.items() if key != "simulator_config_hash"}
    with pytest.raises(LookupError, match="lacks simulator_config_hash"):
        await runner(
            {
                **without_hash,
                "condition_evidence_instrument": evidence_instrument_identity(config),
            }
        )
    with pytest.raises(LookupError, match="lacks instrument identity"):
        await runner(base)
    missing_series = evidence_instrument_identity(config)
    with pytest.raises(LookupError, match="lacks instrument series key"):
        await runner({**base, "condition_evidence_instrument": missing_series})
    spoofed = evidence_instrument_identity(config) | {"matcher_version": "future-v9"}
    with pytest.raises(LookupError, match="matcher_version"):
        await runner({**base, "condition_evidence_instrument": spoofed})

    assert fake_worker.captured == []
    assert list(tmp_path.iterdir()) == []


async def test_present_experimental_identity_must_match_local_instrument(tmp_path, fake_worker):
    config = SimulatorConfig(
        condition_evidence_mode="model_claim_experimental",
        evidence_contract_version="model-claim-v1",
    )
    identity = evidence_instrument_identity(config) | {
        "equivalence_table_version": "future-table-v2",
        "future_optional_field": "tolerated",
    }
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _scenario: airline_toolset(),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )

    with pytest.raises(LookupError, match="equivalence_table_version"):
        await runner(_snapshot_message(config, identity=identity))
    assert fake_worker.captured == []


async def test_legacy_native_message_without_identity_hits_backend_wall(tmp_path, fake_worker):
    config = SimulatorConfig(
        backend="gemini_live_native",
        simulator_release="vertex-live-native-v1",
        feature_flags=SimulatorFeatureFlags(live_native_enabled=True),
    )
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _scenario: airline_toolset(),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
        simulator_live_enabled=False,
    )

    with pytest.raises(LookupError, match="live_native_requires_explicit_evidence_mode"):
        await runner(_snapshot_message(config))
    assert fake_worker.captured == []


async def test_valid_harness_identity_reaches_worker_and_tolerates_future_keys(
    tmp_path, fake_worker
):
    config = _harness_config()
    identity = evidence_instrument_identity(config) | {"future_optional_field": "ok"}
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: _valid_harness_scenario(),
        config_resolver=lambda _cid: CONFIG,
        toolset_factory=lambda _scenario: [],
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )

    result = await runner(_snapshot_message(config, identity=identity))

    assert result.trial_id == "t-abc"
    assert fake_worker.captured[-1]["spec"].simulator_config == config
    assert fake_worker.captured[-1]["spec"].condition_evidence_series_key == (
        evidence_instrument_series_key(
            str(fake_worker.captured[-1]["spec"].simulator_config_hash), config
        )
    )


async def test_harness_series_key_tampering_rejects_before_allocation(tmp_path, fake_worker):
    config = _harness_config()
    message = _snapshot_message(config, identity=evidence_instrument_identity(config))
    message["condition_evidence_instrument"]["series_key"] = "0" * 64
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: _valid_harness_scenario(),
        config_resolver=lambda _cid: (_ for _ in ()).throw(
            AssertionError("config resolver called")
        ),
        toolset_factory=lambda _scenario: (_ for _ in ()).throw(AssertionError("toolset created")),
        artifacts_root=tmp_path,
        live_client=object(),
        genai_client=object(),
    )

    with pytest.raises(LookupError, match="series_key mismatch"):
        await runner(message)
    assert fake_worker.captured == []
    assert list(tmp_path.iterdir()) == []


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

    natural = resolve_perturbation("bargein-natural")
    assert natural is not None and natural.barge_in is not None
    assert natural.id == "bargein-natural-p20"
    assert natural.barge_in.prob == 0.2
    assert natural.barge_in.max_per_call == 1

    echo = resolve_perturbation("echo")
    assert echo is not None and echo.id == "echo-handset-28db"
    assert echo.acoustic_echo is True


def test_realistic_ladder_presets_resolve():
    """D-SNR realistic ladder: ≤6 dB conditions resolve by alias AND id,
    mirroring the existing preset construction pattern (seed=42)."""
    expected = {
        "noise-cafe-6db": ("cafe", 6.0),
        "noise-street-4db": ("street", 4.0),
        "noise-traffic-in-4db": ("traffic-india", 4.0),
        "noise-crowd-3db": ("crowd-chatter", 3.0),
    }
    for pid, (bed, snr) in expected.items():
        spec = resolve_perturbation(pid)  # alias == full id for ladder presets
        assert spec is not None, pid
        assert spec.id == pid
        assert spec.noise is not None
        assert spec.noise.bed == bed
        assert spec.noise.snr_db == snr
        assert spec.seed == 42
        assert spec.degradation is None and spec.barge_in is None


def test_ladder_flip_leaves_existing_ids_alive():
    """C1: only the bare "noise" ALIAS re-targets (now the ladder head,
    cafe @ 6 dB); every legacy full id still resolves to its old spec."""
    alias = resolve_perturbation("noise")
    assert alias is not None and alias.noise is not None
    assert alias.id == "noise-cafe-6db" and alias.noise.snr_db == 6.0
    cafe10 = resolve_perturbation("noise-cafe-10db")
    assert cafe10 is not None and cafe10.noise is not None
    assert cafe10.id == "noise-cafe-10db" and cafe10.noise.snr_db == 10.0
    assert resolve_perturbation("noise") is not cafe10
    traffic10 = resolve_perturbation("noise-traffic-in-10db")
    assert traffic10 is not None and traffic10.noise is not None
    assert traffic10.noise.snr_db == 10.0
    crowd10 = resolve_perturbation("noise-crowd-10db")
    assert crowd10 is not None and crowd10.noise is not None
    assert crowd10.noise.snr_db == 10.0
    p1 = resolve_perturbation("bargein-p1")
    assert p1 is not None and p1.barge_in is not None
    assert (p1.barge_in.prob, p1.barge_in.min_frac, p1.barge_in.max_frac) == (1.0, 0.3, 0.7)


def test_ladder_registered_before_legacy_entries():
    """C1: registration order leads with the realistic ≤6 dB ladder — the
    whole ladder precedes every legacy 10 dB entry in BUILTIN_PERTURBATIONS."""
    order = list(BUILTIN_PERTURBATIONS)
    ladder = ["noise-cafe-6db", "noise-street-4db", "noise-traffic-in-4db", "noise-crowd-3db"]
    legacy = ["noise-cafe-10db", "noise-traffic-in-10db", "noise-crowd-10db"]
    for pid in ladder:
        assert pid in order, f"ladder id {pid} missing from the registry"
    first_legacy_pos = min(order.index(pid) for pid in legacy)
    for pid in ladder:
        assert order.index(pid) < first_legacy_pos, (
            f"ladder id {pid} must be registered before all legacy 10 dB entries"
        )
