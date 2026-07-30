"""Shared fixtures for eval-mocks tests."""

import pytest
from eval_mocks.airline import AIRLINE_IGNORE_FIELDS, airline_toolset, scenario_simple_rebook
from eval_mocks.db import ScenarioDB
from eval_mocks.executor import MockToolExecutor


def _make_airline_executor(scenario=None, failure_overrides=None):
    scenario = scenario or scenario_simple_rebook()
    db = ScenarioDB(scenario, ignore_fields=AIRLINE_IGNORE_FIELDS)
    executor = MockToolExecutor(
        airline_toolset(), db, scenario, failure_overrides=failure_overrides
    )
    return executor, db, scenario


@pytest.fixture
def airline_factory():
    """Callable(scenario=None, failure_overrides=None) -> (executor, db, scenario)."""
    return _make_airline_executor


@pytest.fixture
def airline():
    """(executor, db, scenario) for the simple-rebook scenario."""
    return _make_airline_executor()
