"""Task 8.6 tests: compile hand-written mock source + executor round trip."""

from __future__ import annotations

import pytest
from conftest import TELCO_MOCK_SOURCE, make_single_scenario
from eval_mocks import MockTool, MockToolExecutor, ScenarioDB, canonical_hash_of, task_completion
from fakes import FakeGenAIClient
from scenario_gen.mockgen import (
    MockCompileError,
    build_placeholder_toolset,
    compile_mocks,
    draft_mocks,
)
from scenario_gen.models import WorkflowGraph


def test_compile_hand_written_source():
    toolset = compile_mocks(TELCO_MOCK_SOURCE)
    assert [t.name for t in toolset] == ["lookup_account", "update_plan"]
    assert all(isinstance(t, MockTool) for t in toolset)
    assert toolset[1].writes is True


async def test_compiled_mocks_executor_round_trip():
    toolset = compile_mocks(TELCO_MOCK_SOURCE)
    scenario = make_single_scenario("AC001")
    db = ScenarioDB(scenario)
    executor = MockToolExecutor(toolset, db, scenario)

    lookup = await executor.execute("t1", "lookup_account", {"account_id": "AC001"})
    assert lookup["account"]["plan"] == "basic"
    update = await executor.execute("t2", "update_plan", {"account_id": "AC001", "plan": "premium"})
    assert update == {"updated": True}
    assert task_completion(db, scenario.ground_truth_db) == 1

    bad = await executor.execute("t3", "update_plan", {"account_id": "AC001", "plan": "gold"})
    assert bad["error"]["code"] == "BAD_PLAN"


def test_compile_rejects_missing_build_toolset():
    with pytest.raises(MockCompileError, match="build_toolset"):
        compile_mocks("x = 1\n")


def test_compile_rejects_syntax_error():
    with pytest.raises(MockCompileError):
        compile_mocks("def broken(:\n    pass\n")


def test_restricted_namespace_blocks_io_and_imports():
    with pytest.raises(MockCompileError):
        compile_mocks("import os\n\ndef build_toolset():\n    return []\n")
    with pytest.raises(MockCompileError):
        compile_mocks("f = open('/etc/passwd')\n\ndef build_toolset():\n    return []\n")


def test_compile_rejects_non_mocktool_toolset():
    with pytest.raises(MockCompileError, match="list\\[MockTool\\]"):
        compile_mocks("def build_toolset():\n    return ['nope']\n")


async def test_compiled_auth_mock_can_use_hasattr():
    source = """
def _verify(db, args):
    if hasattr(db, "executor") and db.executor:
        db.executor.set_auth_level(1)
    return {"verified": True}

def build_toolset():
    return [MockTool(
        name="verify",
        description="verify",
        parameters_schema={"type": "object"},
        fn=_verify,
        writes=False,
    )]
"""
    toolset = compile_mocks(source)
    scenario = make_single_scenario("AC001")
    executor = MockToolExecutor(toolset, ScenarioDB(scenario), scenario)

    assert await executor.execute("v1", "verify", {}) == {"verified": True}
    assert executor.auth_level == 1


async def test_placeholder_toolset_calls_perturb_hash(telco_use_case):
    tools = telco_use_case.agent_configs[0].tools
    toolset = build_placeholder_toolset(tools)
    scenario = make_single_scenario("AC001")
    db = ScenarioDB(scenario)
    executor = MockToolExecutor(toolset, db, scenario)
    before = canonical_hash_of(scenario.initial_db)
    result = await executor.execute("v1", "update_plan", {"account_id": "AC001", "plan": "premium"})
    assert result["ok"] is True
    assert db.canonical_hash() != before  # any call is detectable


async def test_draft_mocks_returns_reviewable_source(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json({"rationale": "drafted", "module_source": TELCO_MOCK_SOURCE})
    source = await draft_mocks(
        client, telco_use_case.agent_configs[0].tools, WorkflowGraph(workflows=[])
    )
    assert source == TELCO_MOCK_SOURCE
    # generated source is reviewable code, and compiles after review
    assert compile_mocks(source)
