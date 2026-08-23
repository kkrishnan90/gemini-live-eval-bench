"""Caller simulator schema, immutability, and compatibility tests."""

import json
from pathlib import Path

import pytest
from eval_schemas import Run, SimulatorConfig
from pydantic import ValidationError

HISTORICAL_RUN = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "fixtures"
        / "historical_run_pre_evidence_contract.json"
    ).read_text(encoding="utf-8")
)


def test_old_run_payload_gets_versioned_tts_snapshot_and_hash():
    run = Run.model_validate({"run_id": "legacy", "agent_config_ids": ["a"]})
    assert run.simulator_config.backend == "gemini_tts"
    assert run.simulator_config.simulator_release == "legacy-tts-v1"
    assert run.simulator_config_hash is not None
    assert len(run.simulator_config_hash) == 64


def test_live_native_controlled_snapshot_is_valid_and_frozen():
    config = SimulatorConfig(
        backend="gemini_live_native",
        voice="Aoede",
        language_code="hi-IN",
        simulator_release="vertex-live-native-v1",
        feature_flags={"live_native_enabled": True},
    )
    run = Run(run_id="live", agent_config_ids=["a"], simulator_config=config)
    assert run.simulator_config.model == "gemini-live-2.5-flash-native-audio"
    assert run.simulator_config.vad_mode == "explicit"
    assert run.simulator_config.feature_flags.transactional_prefetch_enabled is False
    with pytest.raises(ValidationError, match="frozen"):
        run.simulator_config.voice = "Kore"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        run.simulator_config = SimulatorConfig()  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        run.simulator_config_hash = "0" * 64  # type: ignore[misc]


def test_live_native_requires_rollout_flag():
    with pytest.raises(ValidationError, match="live_native_enabled"):
        SimulatorConfig(
            backend="gemini_live_native",
            simulator_release="vertex-live-native-v1",
        )


def test_naturalistic_requires_automatic_vad():
    with pytest.raises(ValidationError, match="vad_mode='automatic'"):
        SimulatorConfig(
            backend="gemini_live_native",
            interaction_mode="naturalistic",
            vad_mode="explicit",
            simulator_release="vertex-live-native-v1",
            feature_flags={"live_native_enabled": True},
        )


def test_experimental_audio_capabilities_are_explicitly_gated():
    config = SimulatorConfig(
        backend="gemini_live_native",
        interaction_mode="naturalistic",
        vad_mode="automatic",
        affective_dialog=True,
        proactive_audio=True,
        simulator_release="vertex-live-native-v1",
        feature_flags={
            "live_native_enabled": True,
            "affective_dialog_enabled": True,
            "proactive_audio_enabled": True,
        },
    )
    assert config.affective_dialog is True
    assert config.proactive_audio is True


def test_all_documented_vertex_voices_are_closed_enum():
    schema = SimulatorConfig.model_json_schema()
    voices = schema["properties"]["voice"]["enum"]
    assert len(voices) == 30
    assert {"Kore", "Aoede", "Zephyr", "Sulafat"}.issubset(voices)
    with pytest.raises(ValidationError, match="voice"):
        SimulatorConfig(voice="NotARealVertexVoice")


def test_simulator_hash_rejects_tampered_snapshot():
    with pytest.raises(ValidationError, match="simulator_config_hash"):
        Run(
            run_id="tampered",
            agent_config_ids=["a"],
            simulator_config_hash="0" * 64,
        )


def test_pre_evidence_contract_run_hash_remains_readable_and_round_trippable():
    legacy_hash = HISTORICAL_RUN["simulator_config_hash"]
    run = Run.model_validate(HISTORICAL_RUN)

    assert run.simulator_config.condition_evidence_mode == "legacy_unclassified"
    assert run.simulator_config_hash != legacy_hash
    assert Run.model_validate(run.model_dump(mode="json")) == run


def test_pre_evidence_contract_hash_cannot_authorize_a_new_evidence_mode():
    payload = json.loads(json.dumps(HISTORICAL_RUN))
    payload["simulator_config"].update(
        {
            "condition_evidence_mode": "model_claim_experimental",
            "evidence_contract_version": "model-claim-v1",
        }
    )

    with pytest.raises(ValidationError, match="simulator_config_hash"):
        Run.model_validate(payload)
