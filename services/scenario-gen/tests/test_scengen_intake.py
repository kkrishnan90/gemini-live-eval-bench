"""Task 8.1 tests: input-contract validation errors + the lint matrix."""

from __future__ import annotations

import pytest
from eval_schemas import ToolDef
from scenario_gen.intake import (
    InputContractError,
    lint_tool_names,
    validate_input_contract,
)


def _tool(name: str) -> ToolDef:
    return ToolDef(name=name, description=f"tool {name}", parameters={"type": "object"})


class TestValidateInputContract:
    def test_valid_contract_parses(self, telco_raw):
        use_case = validate_input_contract(telco_raw)
        assert use_case.use_case.name == "Telco support"
        assert use_case.agent_configs[0].tools[1].name == "update_plan"

    def test_missing_overview_yields_friendly_path_error(self, telco_raw):
        del telco_raw["use_case"]["overview"]
        with pytest.raises(InputContractError) as exc:
            validate_input_contract(telco_raw)
        assert any(e.startswith("use_case.overview:") for e in exc.value.errors)
        assert any("required" in e for e in exc.value.errors)

    def test_unknown_field_flagged_with_path(self, telco_raw):
        telco_raw["use_case"]["oops"] = 1
        with pytest.raises(InputContractError) as exc:
            validate_input_contract(telco_raw)
        assert any(e.startswith("use_case.oops:") for e in exc.value.errors)

    def test_non_dict_rejected(self):
        with pytest.raises(InputContractError):
            validate_input_contract(["not", "a", "contract"])  # type: ignore[arg-type]


class TestLintToolNames:
    def test_take_photo_flagged_with_hardware_suggestion(self):
        findings = lint_tool_names([_tool("take_photo")])
        imperative = [f for f in findings if f.code == "imperative_action_name"]
        assert len(imperative) == 1
        f = imperative[0]
        assert f.severity == "warn"
        assert f.suggestion == "hardware_directive"
        assert "greedy" in f.rationale

    def test_hardware_directive_is_clean(self):
        assert lint_tool_names([_tool("hardware_directive")]) == []

    def test_run_flagged_generic(self):
        findings = lint_tool_names([_tool("run")])
        assert [f.code for f in findings] == ["generic_name"]
        assert findings[0].severity == "info"

    def test_short_name_flagged_generic(self):
        findings = lint_tool_names([_tool("fetch")])  # 5 chars, not a verb in the list
        assert [f.code for f in findings] == ["generic_name"]

    def test_send_confirmation_gets_abstracted_suggestion(self):
        findings = lint_tool_names([_tool("send_confirmation")])
        assert findings[0].code == "imperative_action_name"
        assert findings[0].suggestion == "confirmation_directive"

    def test_camera_pattern_without_verb_prefix(self):
        findings = lint_tool_names([_tool("device_camera_trigger")])
        assert findings[0].code == "imperative_action_name"
        assert findings[0].suggestion == "hardware_directive"

    def test_clean_domain_tools_produce_no_findings(self, telco_use_case):
        assert lint_tool_names(telco_use_case.agent_configs[0].tools) == []
