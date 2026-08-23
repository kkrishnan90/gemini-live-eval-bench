"""Shared fail-closed provenance checks for qualification launch tools."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

COMPONENTS = ("api", "orchestrator", "scenario_gen", "web")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")


class QualificationSafetyError(ValueError):
    """A launch input is not bound to verified immutable provenance."""


GitRunner = Callable[[Sequence[str]], str]


def _run_git(argv: Sequence[str]) -> str:
    completed = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "git command failed"
        raise QualificationSafetyError(detail)
    return completed.stdout.strip()


def validate_api_base(value: str) -> str:
    """Require an explicit HTTP(S) origin and remove a trailing slash."""
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise QualificationSafetyError("--api-base must be an explicit http(s) URL")
    if parsed.params or parsed.query or parsed.fragment:
        raise QualificationSafetyError("--api-base must not contain params, a query, or a fragment")
    return value.rstrip("/")


def load_verified_release(
    path: Path,
    *,
    git_runner: GitRunner = _run_git,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a deployed release and prove it describes the local source commit."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QualificationSafetyError(f"cannot read release record {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise QualificationSafetyError("release record must be a JSON object")
    if record.get("state") != "deployed_verified":
        raise QualificationSafetyError("release record state must be deployed_verified")

    release_id = record.get("release_id")
    source = record.get("source")
    build = record.get("build")
    components = record.get("components")
    if not isinstance(release_id, str) or not release_id:
        raise QualificationSafetyError("release record is missing release_id")
    if not isinstance(source, dict) or not isinstance(build, dict):
        raise QualificationSafetyError("release record is missing source/build provenance")
    source_commit = source.get("commit")
    if not isinstance(source_commit, str) or _SHA_RE.fullmatch(source_commit) is None:
        raise QualificationSafetyError("release source commit must be a full lowercase Git SHA")
    if source.get("dirty") is not False or source.get("remotely_fetchable") is not True:
        raise QualificationSafetyError("release source must be clean and remotely fetchable")
    build_id = build.get("id")
    if not isinstance(build_id, str) or not build_id:
        raise QualificationSafetyError("release record is missing build.id")
    if not isinstance(components, dict) or set(components) != set(COMPONENTS):
        raise QualificationSafetyError("release record must contain exactly four components")

    component_provenance: dict[str, dict[str, str]] = {}
    for name in COMPONENTS:
        component = components[name]
        if not isinstance(component, dict):
            raise QualificationSafetyError(f"release component {name} must be an object")
        digest = component.get("digest")
        image = component.get("image")
        if not isinstance(digest, str) or _DIGEST_RE.fullmatch(digest) is None:
            raise QualificationSafetyError(f"release component {name} has an invalid digest")
        if not isinstance(image, str) or not image.endswith(f"@{digest}"):
            raise QualificationSafetyError(f"release component {name} image is not digest-bound")
        component_provenance[name] = {"image": image, "digest": digest}

    local_commit = git_runner(("git", "rev-parse", "HEAD")).strip()
    if local_commit != source_commit:
        raise QualificationSafetyError(
            f"local source {local_commit or '<empty>'} does not match release {source_commit}"
        )

    provenance = {
        "release_id": release_id,
        "source_commit": source_commit,
        "build_id": build_id,
        "build_url": build.get("url"),
        "components": component_provenance,
    }
    return record, provenance


def qualification_metadata(provenance: dict[str, Any]) -> dict[str, Any]:
    """Return the common non-variance-grade qualification metadata block."""
    return {
        "release_provenance": provenance,
        "evidence_grade": "not_variance_grade",
        "superseded_by": "stage2_paired_seed_matrix_k_gte_3",
        "release_verdict_authority": False,
    }
