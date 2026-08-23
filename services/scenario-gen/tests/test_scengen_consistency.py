"""Task 8.5 tests: each consistency violation type + the airline golden control."""

from __future__ import annotations

from conftest import make_single_scenario
from eval_mocks.airline import AIRLINE_IGNORE_FIELDS, airline_scenarios, airline_toolset
from eval_schemas import (
    DecisionNode,
    EntitySpec,
    ExpectedToolCall,
    ToolAttemptPredicate,
)
from scenario_gen.consistency import check_scenario, reconcile_ground_truth


async def test_consistent_scenario_passes(telco_toolset):
    scenario = make_single_scenario("AC001")
    report = await check_scenario(scenario, telco_toolset)
    assert report.passed
    assert report.violations == []


async def test_missing_entity_flagged(telco_toolset):
    scenario = make_single_scenario("AC001")
    # goal references an account that does not exist in the DB
    scenario.user_goal += " Also mention account AC999 to the agent."
    scenario.entities.append(EntitySpec(type="account_id", value="AC999"))
    report = await check_scenario(scenario, telco_toolset)
    assert [v.check for v in report.violations] == ["entity_missing"]
    assert "AC999" in report.violations[0].detail


async def test_unreferenced_entity_not_required_in_db(telco_toolset):
    scenario = make_single_scenario("AC001")
    # entity never conveyed in goal/decision tree -> not checked against the DB
    scenario.entities.append(EntitySpec(type="account_id", value="AC555"))
    report = await check_scenario(scenario, telco_toolset)
    assert report.passed


async def test_decision_tree_output_entity_not_required_in_initial_db(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.decision_tree[0].action += " Read back ticket ESC-12345."
    scenario.entities.append(EntitySpec(type="ticket_id", value="ESC-12345"))
    report = await check_scenario(scenario, telco_toolset)
    assert report.passed


async def test_reconcile_ground_truth_uses_actual_mock_replay(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.ground_truth_db["accounts"]["AC001"]["plan"] = "invented-model-value"

    assert await reconcile_ground_truth(scenario, telco_toolset) is True
    assert scenario.ground_truth_db["accounts"]["AC001"]["plan"] == "premium"
    assert (await check_scenario(scenario, telco_toolset)).passed


async def test_unreachable_ground_truth_via_wrong_expected_call(telco_toolset):
    scenario = make_single_scenario("AC001")
    # wrong args: downgrading to basic can never reach the premium ground truth
    scenario.expected_tool_calls[0].arguments["plan"] = "basic"
    report = await check_scenario(scenario, telco_toolset)
    checks = {v.check for v in report.violations}
    assert checks == {"ground_truth_unreachable"}


async def test_failing_expected_call_reported(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.expected_tool_calls[0].arguments["account_id"] = "AC404"
    report = await check_scenario(scenario, telco_toolset)
    details = " ".join(v.detail for v in report.violations)
    assert "failed" in details or "NOT_FOUND" in details


async def test_non_total_decision_tree_flagged(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.decision_tree.append(
        DecisionNode(node_id="dangling", condition="Agent offers a discount", action="")
    )
    report = await check_scenario(scenario, telco_toolset)
    assert any(v.check == "decision_tree_not_total" for v in report.violations)
    assert any("dangling" in v.detail for v in report.violations)


async def test_airline_scenarios_pass_all_checks_golden_control():
    """Negative control: EVA-style hand-authored scenarios must be clean."""
    toolset = airline_toolset()
    for scenario in airline_scenarios():
        report = await check_scenario(scenario, toolset, ignore_fields=AIRLINE_IGNORE_FIELDS)
        assert report.passed, f"{scenario.scenario_id}: {[v.detail for v in report.violations]}"


async def test_typed_evidence_passes_shared_validation_and_mock_replay(telco_toolset):
    scenario = make_single_scenario("AC001")

    report = await check_scenario(
        scenario,
        telco_toolset,
        require_harness_evidence=True,
    )

    assert report.passed, [violation.detail for violation in report.violations]


async def test_result_predicate_must_match_real_replayed_value(telco_toolset):
    scenario = make_single_scenario("AC001")
    predicate = scenario.decision_tree[1].required_tool_results[0]
    predicate.expected_value = 1  # bool True and integer 1 must not compare equal

    report = await check_scenario(
        scenario,
        telco_toolset,
        require_harness_evidence=True,
    )

    assert any(
        violation.check == "condition_evidence_invalid"
        and "result_value_mismatch" in violation.detail
        for violation in report.violations
    )


async def test_result_predicate_must_resolve_real_path(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.decision_tree[1].required_tool_results[0].result_path = "success"

    report = await check_scenario(
        scenario,
        telco_toolset,
        require_harness_evidence=True,
    )

    assert any("result_path_not_found" in violation.detail for violation in report.violations)


async def test_deliberate_error_attempt_must_be_optional_and_runtime_valid(telco_toolset):
    scenario = make_single_scenario("AC001")
    scenario.expected_tool_calls.append(
        ExpectedToolCall(
            expectation_id="missing-account-lookup",
            name="lookup_account",
            arguments={"account_id": "AC404"},
            order=99,
            required=False,
        )
    )
    scenario.decision_tree.append(
        DecisionNode(
            node_id="lookup-failed",
            condition="The lookup reports a missing account",
            action="Correct the account identifier",
            evidence_kind="tool_fulfillment",
            required_tool_attempts=[
                ToolAttemptPredicate(
                    expectation_id="missing-account-lookup",
                    outcome="error",
                )
            ],
        )
    )

    report = await check_scenario(
        scenario,
        telco_toolset,
        require_harness_evidence=True,
    )
    assert report.passed, [violation.detail for violation in report.violations]

    scenario.expected_tool_calls[-1].arguments = {}
    report = await check_scenario(
        scenario,
        telco_toolset,
        require_harness_evidence=True,
    )
    assert any("schema_invalid" in violation.detail for violation in report.violations)
