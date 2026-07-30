"""Golden-fixture round-trip tests for every top-level model."""

import json
from pathlib import Path

import pytest
from eval_schemas import (
    AgentConfig,
    AuditEvent,
    BusEvent,
    PerturbationSpec,
    Run,
    Scenario,
    Trial,
    UseCase,
)

FIXTURES = Path(__file__).parent / "fixtures"

CASES = [
    (Scenario, "scenario.json"),
    (AgentConfig, "agent_config.json"),
    (UseCase, "use_case.json"),
    (Trial, "trial.json"),
    (Run, "run.json"),
    (BusEvent, "bus_event.json"),
    (AuditEvent, "audit_event.json"),
    (PerturbationSpec, "perturbation.json"),
]


@pytest.mark.parametrize(
    "model_cls,fixture", CASES, ids=[c[1].removesuffix(".json") for c in CASES]
)
def test_roundtrip(model_cls, fixture):
    """fixture -> model -> model_dump_json -> reparse -> equal."""
    raw = (FIXTURES / fixture).read_text()
    model = model_cls.model_validate_json(raw)
    dumped = model.model_dump_json()
    reparsed = model_cls.model_validate_json(dumped)
    assert reparsed == model
    # And the dumped JSON is stable through a second cycle.
    assert reparsed.model_dump_json() == dumped


@pytest.mark.parametrize(
    "model_cls,fixture", CASES, ids=[c[1].removesuffix(".json") for c in CASES]
)
def test_fixture_is_valid_json(model_cls, fixture):
    json.loads((FIXTURES / fixture).read_text())


def test_bus_event_preserves_extra_fields():
    """events.py is permissive: unknown emitter fields survive the round trip."""
    raw = (FIXTURES / "bus_event.json").read_text()
    event = BusEvent.model_validate_json(raw)
    dumped = json.loads(event.model_dump_json())
    assert dumped["flush_reason"] == "user_barge_in"


def test_audit_event_preserves_extra_fields():
    raw = (FIXTURES / "audit_event.json").read_text()
    event = AuditEvent.model_validate_json(raw)
    dumped = json.loads(event.model_dump_json())
    assert dumped["scheduling"] == "WHEN_IDLE"
