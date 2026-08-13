"""Negative-path tests: invalid enums, missing required fields, extra-field policy."""

import json
from pathlib import Path

import pytest
from eval_schemas import (
    DEFAULT_LIVE_MODEL,
    DEFAULT_THRESHOLDS,
    AgentConfig,
    LiveModelId,
    Run,
    Scenario,
    Trial,
    TrialState,
)
from pydantic import ValidationError

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_invalid_trial_state_rejected():
    data = _load("trial.json")
    data["state"] = "exploded"
    with pytest.raises(ValidationError, match="state"):
        Trial.model_validate(data)


def test_valid_trial_states_accepted():
    data = _load("trial.json")
    for state in ("queued", "running", "completed", "validating", "scored", "failed_infra"):
        assert Trial.model_validate({**data, "state": state}).state == TrialState(state)


def test_invalid_intent_type_rejected():
    data = _load("scenario.json")
    data["intent_type"] = "quadruple"
    with pytest.raises(ValidationError, match="intent_type"):
        Scenario.model_validate(data)


@pytest.mark.parametrize("field", ["trial_id", "run_id", "scenario_id", "agent_config_id"])
def test_trial_missing_required_field(field):
    data = _load("trial.json")
    del data[field]
    with pytest.raises(ValidationError, match=field):
        Trial.model_validate(data)


@pytest.mark.parametrize(
    "field", ["scenario_id", "domain", "intent_type", "user_goal", "persona_id"]
)
def test_scenario_missing_required_field(field):
    data = _load("scenario.json")
    del data[field]
    with pytest.raises(ValidationError, match=field):
        Scenario.model_validate(data)


def test_run_missing_required_field():
    data = _load("run.json")
    del data["agent_config_ids"]
    with pytest.raises(ValidationError, match="agent_config_ids"):
        Run.model_validate(data)


def test_strict_models_forbid_extra_fields():
    data = _load("agent_config.json")
    data["surprise"] = 1
    with pytest.raises(ValidationError, match="surprise"):
        AgentConfig.model_validate(data)


def test_agent_config_model_defaults_to_native_audio():
    """Old payloads without 'model' get the default; explicit value is preserved."""
    # No model specified → default
    cfg_default = AgentConfig(config_id="x", system_instruction="Hi.")
    assert cfg_default.model == DEFAULT_LIVE_MODEL
    assert cfg_default.model == "gemini-live-2.5-flash-native-audio"

    # Explicit preview model accepted
    cfg_preview = AgentConfig(
        config_id="y",
        system_instruction="Hi.",
        model="gemini-3.5-flash-live-preview",
    )
    assert cfg_preview.model == "gemini-3.5-flash-live-preview"

    # Fixture without model field still round-trips (default fills in)
    data = _load("agent_config.json")
    assert "model" not in data
    parsed = AgentConfig.model_validate(data)
    assert parsed.model == DEFAULT_LIVE_MODEL


def test_agent_config_unknown_model_rejected():
    """A model id that is not in LiveModelId must be rejected at parse time."""
    with pytest.raises(ValidationError, match="model"):
        AgentConfig.model_validate(
            {"config_id": "z", "system_instruction": "Hi.", "model": "gemini-2-pro-turbo-max"}
        )


@pytest.mark.parametrize("model_id", [
    "gemini-live-2.5-flash-native-audio",
    "gemini-3.5-flash-live-preview",
    "gemini-3.5-flash-lite-live-preview",
])
def test_agent_config_all_live_model_ids_accepted(model_id: str):
    cfg = AgentConfig(config_id="x", system_instruction="Hi.", model=model_id)  # type: ignore[arg-type]
    assert cfg.model == model_id


def test_run_threshold_defaults():
    run = Run(run_id="r1", agent_config_ids=["a"])
    assert run.thresholds == DEFAULT_THRESHOLDS
    assert run.thresholds == {
        "task_completion": 1.0,
        "faithfulness": 0.5,
        "speech_fidelity": 0.95,
        "turn_taking": 0.8,
        "progression": 0.5,
        "conciseness": 0.5,
        "tonality": 0.7,
        "fcsr": 0.9,
        "instruction_following": 0.85,
        "adversarial_robustness": 0.9,
        "context_retention": 0.8,
    }
    # Default dict must be a copy, not the shared module constant.
    run.thresholds["task_completion"] = 0.0
    assert DEFAULT_THRESHOLDS["task_completion"] == 1.0
