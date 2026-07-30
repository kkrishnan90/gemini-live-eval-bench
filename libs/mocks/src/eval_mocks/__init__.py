"""eval-mocks: deterministic mock tool executor + Task Completion metric."""

from .completion import completion_report, task_completion
from .db import Diff, ScenarioDB, canonical_hash_of, canonicalize
from .executor import (
    CallRecord,
    Classification,
    FailureRule,
    MockTool,
    MockToolExecutor,
    validate_args,
)
from .registry import ignore_fields_for, known_domains, register_toolset, toolset_for

__all__ = [
    "CallRecord",
    "Classification",
    "Diff",
    "FailureRule",
    "MockTool",
    "MockToolExecutor",
    "ScenarioDB",
    "canonical_hash_of",
    "canonicalize",
    "completion_report",
    "ignore_fields_for",
    "known_domains",
    "register_toolset",
    "task_completion",
    "toolset_for",
    "validate_args",
]
