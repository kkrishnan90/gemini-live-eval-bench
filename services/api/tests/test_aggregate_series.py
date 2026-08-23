from __future__ import annotations

import pytest
from api.aggregate import SeriesIdentityError, build_results, validate_series_identity


def _row(trial_id: str, series_key: str | None, *, executed: bool = True) -> dict:
    usage = None
    if executed:
        usage = {"condition_evidence": {}}
        if series_key is not None:
            usage["condition_evidence"]["instrument_series_key"] = series_key
    return {
        "trial_id": trial_id,
        "agent_config_id": "cfg",
        "scenario_id": "scenario",
        "perturbation_id": None,
        "usage": usage,
        "state": "scored",
        "passes": {"eva_a": True, "eva_x": True, "eva_s": True},
    }


def test_historical_all_unkeyed_rows_remain_readable() -> None:
    rows = [_row("old-1", None), _row("old-2", None)]
    validate_series_identity(rows, None)
    assert build_results(rows, None, resamples=10)


def test_expected_series_refuses_missing_or_mismatched_executed_rows() -> None:
    expected = "a" * 64
    with pytest.raises(SeriesIdentityError, match="old-1"):
        validate_series_identity([_row("old-1", None)], expected)
    with pytest.raises(SeriesIdentityError, match="other-1"):
        validate_series_identity([_row("other-1", "b" * 64)], expected)


def test_unkeyed_run_refuses_keyed_trial_and_unexecuted_rows_are_ignored() -> None:
    with pytest.raises(SeriesIdentityError, match="unkeyed run contains keyed"):
        validate_series_identity([_row("new-1", "a" * 64)], None)
    validate_series_identity([_row("queued", None, executed=False)], "a" * 64)


def test_mixed_series_cannot_reach_aggregation() -> None:
    rows = [_row("one", "a" * 64), _row("two", "b" * 64)]
    with pytest.raises(SeriesIdentityError, match="two"):
        build_results(rows, None, resamples=10, expected_series_key="a" * 64)
