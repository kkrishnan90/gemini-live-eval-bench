"""DbResolvers round-trip: rows written via ApiStore resolve back into
schemas through the orchestrator's DB-backed resolvers (shared sqlite)."""

from __future__ import annotations

import pytest
from api.db_ext import ApiStore
from eval_mocks.airline import scenario_simple_rebook
from eval_schemas import AgentConfig, PerturbationSpec
from orchestrator import DbResolvers, resolve_perturbation


@pytest.fixture
def api_store(store) -> ApiStore:
    return ApiStore(store.engine)


@pytest.fixture
def resolvers(store) -> DbResolvers:
    return DbResolvers(store.engine)


async def test_scenario_round_trip(api_store, resolvers):
    scenario = scenario_simple_rebook()
    await api_store.upsert_scenario(scenario)
    resolved = await resolvers.scenario_resolver(scenario.scenario_id)
    assert resolved == scenario


async def test_config_round_trip(api_store, resolvers):
    config = AgentConfig(
        config_id="zomato-rider-hi-v1",
        system_instruction="RESPOND IN HINDI.",
        voice="Kore",
        language="hi-IN",
    )
    await api_store.upsert_agent_configs([config])
    resolved = await resolvers.config_resolver("zomato-rider-hi-v1")
    assert resolved == config


async def test_missing_rows_raise_lookup_error(resolvers):
    with pytest.raises(LookupError, match="scenario 'ghost'"):
        await resolvers.scenario_resolver("ghost")
    with pytest.raises(LookupError, match="agent config 'ghost'"):
        await resolvers.config_resolver("ghost")


def test_perturbation_registry_stable_ids(resolvers):
    for alias, spec_id in [
        ("noise", "noise-cafe-10db"),
        ("telephony", "telephony-mulaw"),
        ("combined", "combined-cafe10-mulaw"),
        ("bargein", "bargein-p1"),
    ]:
        by_alias = resolvers.perturbation_resolver(alias)
        assert isinstance(by_alias, PerturbationSpec)
        assert by_alias.id == spec_id
        assert resolvers.perturbation_resolver(spec_id) == by_alias
    assert resolve_perturbation("none") is None
    with pytest.raises(LookupError, match="unknown perturbation"):
        resolve_perturbation("earthquake")
