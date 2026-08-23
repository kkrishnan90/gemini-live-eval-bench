"""Fail closed unless this checkout can produce a reproducible release.

The command intentionally performs no deployment. It refreshes ``origin``
tracking refs, proves that ``HEAD`` is contained by a fetched remote branch,
and runs the deterministic release quality matrix.
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class ReleasePreflightError(RuntimeError):
    """A release-readiness invariant was not satisfied."""


class Runner(Protocol):
    def __call__(
        self,
        command: Sequence[str],
        *,
        cwd: Path,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


QUALITY_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("uvx", "ruff", "check", "."),
    ("uvx", "ruff", "format", "--check", "libs", "services", "scripts", "tests"),
    ("uv", "run", "pytest", "-m", "not integration", "-q"),
    ("npm", "--prefix", "web", "run", "test", "--", "--run"),
    ("npm", "--prefix", "web", "run", "lint"),
    ("npm", "--prefix", "web", "run", "build"),
    ("terraform", "-chdir=infra", "fmt", "-check", "-recursive"),
    ("terraform", "-chdir=infra", "init", "-backend=false", "-input=false"),
    ("terraform", "-chdir=infra", "validate"),
)


def _subprocess_runner(
    command: Sequence[str],
    *,
    cwd: Path,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - argv is a fixed internal sequence
        list(command),
        cwd=cwd,
        check=False,
        text=True,
        capture_output=capture_output,
    )


def _run_checked(
    runner: Runner,
    command: Sequence[str],
    *,
    root: Path,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    try:
        result = runner(command, cwd=root, capture_output=capture_output)
    except FileNotFoundError as exc:
        raise ReleasePreflightError(f"required executable not found: {command[0]}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise ReleasePreflightError(f"command failed: {' '.join(command)}{suffix}")
    return result


def verify_source(root: Path, *, runner: Runner = _subprocess_runner) -> str:
    """Return ``HEAD`` SHA after clean-tree and remote-ancestry checks."""
    status = _run_checked(
        runner,
        ("git", "status", "--porcelain=v1", "--untracked-files=all"),
        root=root,
        capture_output=True,
    ).stdout.strip()
    if status:
        preview = "\n".join(status.splitlines()[:20])
        raise ReleasePreflightError(f"worktree is not clean:\n{preview}")

    head = _run_checked(
        runner,
        ("git", "rev-parse", "HEAD"),
        root=root,
        capture_output=True,
    ).stdout.strip()
    _run_checked(
        runner,
        ("git", "fetch", "--quiet", "--prune", "origin"),
        root=root,
        capture_output=True,
    )
    containing_refs = _run_checked(
        runner,
        (
            "git",
            "for-each-ref",
            f"--contains={head}",
            "--format=%(refname)",
            "refs/remotes/origin",
        ),
        root=root,
        capture_output=True,
    ).stdout.splitlines()
    remote_branches = [
        ref.strip()
        for ref in containing_refs
        if ref.strip() and ref.strip() != "refs/remotes/origin/HEAD"
    ]
    if not remote_branches:
        raise ReleasePreflightError(
            f"HEAD {head} is not contained by any fetched origin branch; push/merge it first"
        )
    return head


def run_quality_matrix(root: Path, *, runner: Runner = _subprocess_runner) -> None:
    for command in QUALITY_COMMANDS:
        _run_checked(runner, command, root=root)


def verify_release_ready(root: Path, *, runner: Runner = _subprocess_runner) -> str:
    head = verify_source(root, runner=runner)
    run_quality_matrix(root, runner=runner)
    return head


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify clean, remotely fetchable source and all deterministic release gates."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (defaults to this script's repository)",
    )
    args = parser.parse_args()
    try:
        head = verify_release_ready(args.root.resolve())
    except ReleasePreflightError as exc:
        raise SystemExit(f"RELEASE PREFLIGHT FAILED: {exc}") from exc
    print(f"RELEASE PREFLIGHT PASSED: source_commit={head}")


if __name__ == "__main__":
    main()
