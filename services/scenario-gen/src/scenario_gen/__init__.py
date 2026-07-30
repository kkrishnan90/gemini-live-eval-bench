"""scenario-gen: the §6 scenario-generation pipeline for the Live Eval Bench."""

from .compose import compose_multi_intent, design_adversarial, resolve_record_collisions
from .consistency import check_scenario, resolve_runtime_toolset
from .intake import InputContractError, lint_tool_names, validate_input_contract
from .jointgen import coerce_scenario, generate_scenario
from .llm import DEFAULT_BRAIN_MODEL, DEFAULT_REVIEW_MODEL, GenerationError
from .mockgen import (
    MockCompileError,
    build_placeholder_toolset,
    compile_mocks,
    draft_mocks,
)
from .models import (
    AdversarialDesign,
    CheckReport,
    CheckViolation,
    Discard,
    GenConfig,
    LintFinding,
    Policy,
    PolicySpec,
    PoolReport,
    StageCounts,
    ViolationCheck,
    Workflow,
    WorkflowGraph,
)
from .pipeline import GenClients, PipelineError, generate_pool, mark_reviewed
from .policyspec import build_workflow_graph, extract_policies
from .stress import stress_test

__all__ = [
    "DEFAULT_BRAIN_MODEL",
    "DEFAULT_REVIEW_MODEL",
    "AdversarialDesign",
    "CheckReport",
    "CheckViolation",
    "Discard",
    "GenClients",
    "GenConfig",
    "GenerationError",
    "InputContractError",
    "LintFinding",
    "MockCompileError",
    "PipelineError",
    "Policy",
    "PolicySpec",
    "PoolReport",
    "StageCounts",
    "ViolationCheck",
    "Workflow",
    "WorkflowGraph",
    "build_placeholder_toolset",
    "build_workflow_graph",
    "check_scenario",
    "coerce_scenario",
    "compile_mocks",
    "compose_multi_intent",
    "design_adversarial",
    "draft_mocks",
    "extract_policies",
    "generate_pool",
    "generate_scenario",
    "lint_tool_names",
    "mark_reviewed",
    "resolve_record_collisions",
    "resolve_runtime_toolset",
    "stress_test",
    "validate_input_contract",
]
