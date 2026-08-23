"""C2/G1 perturbation flag fields: defaults, round-trip stability, strictness."""

import json
from pathlib import Path

import pytest
from eval_schemas import DegradationSpec, NoiseSpec, PerturbationSpec
from pydantic import ValidationError

FIXTURES = Path(__file__).parent / "fixtures"


def test_new_flags_default_false_when_absent():
    """Legacy payloads (v0.9 fixtures) parse with both flags off."""
    data = json.loads((FIXTURES / "perturbation.json").read_text())
    spec = PerturbationSpec.model_validate(data)
    assert spec.noise.dynamic_events is False
    assert spec.degradation.volume_fluctuation is False
    assert NoiseSpec(bed="cafe", snr_db=10.0).dynamic_events is False
    assert DegradationSpec().volume_fluctuation is False


def test_set_flags_survive_round_trip():
    spec = PerturbationSpec(
        id="flags",
        noise=NoiseSpec(bed="cafe", snr_db=8.0, dynamic_events=True),
        degradation=DegradationSpec(mulaw_8k=True, volume_fluctuation=True),
        seed=1,
    )
    dumped = spec.model_dump_json()
    reparsed = PerturbationSpec.model_validate_json(dumped)
    assert reparsed == spec
    assert reparsed.noise.dynamic_events is True
    assert reparsed.degradation.volume_fluctuation is True
    assert reparsed.model_dump_json() == dumped  # stable through a second cycle


@pytest.mark.parametrize("field", ["dynamic_events"])
def test_noise_spec_flag_rejects_non_bool(field):
    with pytest.raises(ValidationError, match=field):
        NoiseSpec(bed="cafe", snr_db=1.0, **{field: "maybe"})


@pytest.mark.parametrize("field", ["volume_fluctuation"])
def test_degradation_spec_flag_rejects_non_bool(field):
    with pytest.raises(ValidationError, match=field):
        DegradationSpec(**{field: "maybe"})


def test_strict_model_still_forbids_extra_fields():
    with pytest.raises(ValidationError, match="surprise"):
        NoiseSpec(bed="cafe", snr_db=1.0, surprise=True)
