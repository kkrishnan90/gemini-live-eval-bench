from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts.verify_release_ready import (
    QUALITY_COMMANDS,
    ReleasePreflightError,
    run_quality_matrix,
    verify_source,
)


class FakeRunner:
    def __init__(
        self,
        outputs: dict[tuple[str, ...], tuple[int, str, str]] | None = None,
    ) -> None:
        self.outputs = outputs or {}
        self.commands: list[tuple[str, ...]] = []

    def __call__(
        self,
        command: Sequence[str],
        *,
        cwd: Path,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output
        argv = tuple(command)
        self.commands.append(argv)
        returncode, stdout, stderr = self.outputs.get(argv, (0, "", ""))
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)


def _source_outputs(*, status: str = "", refs: str = "refs/remotes/origin/main\n"):
    head = "a" * 40
    return {
        ("git", "status", "--porcelain=v1", "--untracked-files=all"): (0, status, ""),
        ("git", "rev-parse", "HEAD"): (0, f"{head}\n", ""),
        ("git", "fetch", "--quiet", "--prune", "origin"): (0, "", ""),
        (
            "git",
            "for-each-ref",
            f"--contains={head}",
            "--format=%(refname)",
            "refs/remotes/origin",
        ): (0, refs, ""),
    }


def test_verify_source_accepts_clean_head_on_origin_branch(tmp_path: Path):
    runner = FakeRunner(_source_outputs())

    assert verify_source(tmp_path, runner=runner) == "a" * 40
    assert ("git", "fetch", "--quiet", "--prune", "origin") in runner.commands


def test_verify_source_rejects_dirty_tree_before_fetch(tmp_path: Path):
    runner = FakeRunner(_source_outputs(status=" M cloudbuild.yaml\n?? scratch.txt\n"))

    with pytest.raises(ReleasePreflightError, match="worktree is not clean"):
        verify_source(tmp_path, runner=runner)
    assert all(command[:2] != ("git", "fetch") for command in runner.commands)


def test_verify_source_rejects_head_absent_from_origin_branches(tmp_path: Path):
    runner = FakeRunner(_source_outputs(refs="refs/remotes/origin/HEAD\n"))

    with pytest.raises(ReleasePreflightError, match="push/merge it first"):
        verify_source(tmp_path, runner=runner)


def test_quality_matrix_runs_every_required_gate(tmp_path: Path):
    runner = FakeRunner()

    run_quality_matrix(tmp_path, runner=runner)

    assert runner.commands == list(QUALITY_COMMANDS)


def test_quality_matrix_fails_closed_on_first_error(tmp_path: Path):
    failing = QUALITY_COMMANDS[3]
    runner = FakeRunner({failing: (1, "", "web tests failed")})

    with pytest.raises(ReleasePreflightError, match="web tests failed"):
        run_quality_matrix(tmp_path, runner=runner)
    assert runner.commands == list(QUALITY_COMMANDS[:4])
