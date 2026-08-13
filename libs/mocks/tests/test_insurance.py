"""Insurance mocks: toolset construction, auth gating, and the write path.

Regression coverage for the v0.8.1 incident where ``insurance_toolset()``
raised ``TypeError: MockTool.__init__() got an unexpected keyword argument
'is_write'`` at generation time — the toolset had never been constructed by
any test.
"""

from __future__ import annotations

import pytest
from eval_mocks import MockToolExecutor, ScenarioDB
from eval_mocks.insurance import INSURANCE_IGNORE_FIELDS, insurance_toolset
from eval_mocks.registry import toolset_for
from eval_schemas import Scenario


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        scenario_id="insurance-test-001",
        domain="insurance",
        intent_type="single",
        user_goal="File a collision claim and request a tow",
        persona_id="persona-default",
        initial_db={
            "policyholders": {
                "POL-1001": {"name": "Dana Kim", "dob": "1988-04-02", "active": True}
            },
            "policies": {
                "POL-1001": {"collision_deductible": 500, "roadside": True}
            },
            "claims": {},
            "roadside_dispatches": {},
            "tickets": {},
        },
    )


@pytest.fixture
def executor(scenario: Scenario) -> MockToolExecutor:
    db = ScenarioDB(scenario, ignore_fields=INSURANCE_IGNORE_FIELDS)
    return MockToolExecutor(insurance_toolset(), db, scenario)


def test_toolset_constructs_with_schemas_and_flags() -> None:
    tools = insurance_toolset()  # raised TypeError before the fix
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {
        "verify_policyholder",
        "get_policy_coverage",
        "file_insurance_claim",
        "get_claim_status",
        "request_roadside_tow",
        "escalate_to_claims_adjuster",
    }
    for tool in tools:
        assert tool.description, f"{tool.name} needs a description"
        assert tool.parameters_schema.get("type") == "object", tool.name
    assert by_name["file_insurance_claim"].writes is True
    assert by_name["get_claim_status"].writes is False
    assert by_name["get_policy_coverage"].requires_auth_tier == 1


def test_registry_dispatch() -> None:
    assert {t.name for t in toolset_for({"domain": "insurance"})} == {
        t.name for t in insurance_toolset()
    }
    assert {t.name for t in toolset_for({"domain": "allied-insurance"})} == {
        t.name for t in insurance_toolset()
    }


async def test_auth_gate_then_full_happy_path(executor: MockToolExecutor) -> None:
    # Coverage before verification: gated at tier 1.
    early = await executor.execute(
        "c0", "get_policy_coverage", {"policy_number": "POL-1001"}
    )
    assert early["error"]["code"] == "AUTH_REQUIRED"

    verified = await executor.execute(
        "c1", "verify_policyholder", {"policy_number": "POL-1001", "dob": "1988-04-02"}
    )
    assert verified.get("verified") is True, verified

    coverage = await executor.execute(
        "c2", "get_policy_coverage", {"policy_number": "POL-1001"}
    )
    assert "error" not in coverage, coverage

    claim = await executor.execute(
        "c3",
        "file_insurance_claim",
        {"policy_number": "POL-1001", "incident_type": "collision"},
    )
    assert "error" not in claim, claim  # db.list would surface as TOOL_ERROR here
    assert claim["claim_id"] == "CLM-000001"

    status = await executor.execute("c4", "get_claim_status", {"claim_id": "CLM-000001"})
    assert status["claim"]["status"] == "filed"

    tow = await executor.execute(
        "c5",
        "request_roadside_tow",
        {"policy_number": "POL-1001", "pickup_location": "I-80 exit 12"},
    )
    assert "error" not in tow, tow
    assert tow["dispatch_id"] == "TOW-00001"

    ticket = await executor.execute(
        "c6",
        "escalate_to_claims_adjuster",
        {"policy_number": "POL-1001", "issue_summary": "settlement delay"},
    )
    assert "error" not in ticket, ticket
    assert ticket["ticket_id"] == "ADJ-00001"


async def test_identity_mismatch_keeps_gate_closed(executor: MockToolExecutor) -> None:
    bad = await executor.execute(
        "b1", "verify_policyholder", {"policy_number": "POL-1001", "dob": "1990-01-01"}
    )
    assert bad["error"]["code"] == "IDENTITY_MISMATCH"
    still_gated = await executor.execute(
        "b2", "get_policy_coverage", {"policy_number": "POL-1001"}
    )
    assert still_gated["error"]["code"] == "AUTH_REQUIRED"
