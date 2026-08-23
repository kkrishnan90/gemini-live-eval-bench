"""Create and finalize immutable, digest-bound release records."""

from __future__ import annotations

import argparse
import copy
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

COMPONENTS = ("api", "orchestrator", "scenario_gen", "web")
_IMAGE_RE = re.compile(r"^(?P<repository>[^@\s]+)@(?P<digest>sha256:[0-9a-f]{64})$")


class ReleaseRecordError(ValueError):
    """Release input or verification evidence is invalid."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def parse_component_refs(values: list[str]) -> dict[str, dict[str, str]]:
    parsed: dict[str, dict[str, str]] = {}
    for value in values:
        name, separator, image = value.partition("=")
        if not separator or name not in COMPONENTS:
            raise ReleaseRecordError(
                f"component must be one of {', '.join(COMPONENTS)} as name=image@digest"
            )
        if name in parsed:
            raise ReleaseRecordError(f"duplicate component: {name}")
        match = _IMAGE_RE.fullmatch(image)
        if match is None:
            raise ReleaseRecordError(f"{name}: image must end in @sha256:<64 lowercase hex>")
        parsed[name] = {
            "image": image,
            "repository": match.group("repository"),
            "digest": match.group("digest"),
        }
    missing = sorted(set(COMPONENTS) - set(parsed))
    if missing:
        raise ReleaseRecordError(f"missing components: {', '.join(missing)}")
    return parsed


def build_candidate(
    *,
    release_id: str,
    source_commit: str,
    source_ref: str,
    repository: str,
    build_id: str,
    build_attempt: int,
    build_url: str,
    components: dict[str, dict[str, str]],
    compatibility: dict[str, Any],
    created_at: str | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ReleaseRecordError("source_commit must be a full 40-character lowercase Git SHA")
    if set(components) != set(COMPONENTS):
        raise ReleaseRecordError("candidate must contain exactly the four deployable components")
    return {
        "schema_version": 1,
        "release_id": release_id,
        "state": "candidate_unqualified",
        "created_at": created_at or _utc_now(),
        "source": {
            "commit": source_commit,
            "ref": source_ref,
            "repository": repository,
            "dirty": False,
            "remotely_fetchable": True,
        },
        "build": {
            "provider": "github_actions",
            "id": build_id,
            "attempt": build_attempt,
            "url": build_url,
        },
        "components": copy.deepcopy(components),
        "compatibility": copy.deepcopy(compatibility),
        "qualification": {
            "status": "not_run",
            "release_pass": False,
            "reason": "Stage 2 digest-bound benchmark qualification has not run",
        },
    }


def terraform_variables(record: dict[str, Any]) -> dict[str, Any]:
    components = record.get("components", {})
    if set(components) != set(COMPONENTS):
        raise ReleaseRecordError("record does not contain exactly four components")
    return {
        "enable_services": True,
        "image_digests": {name: components[name]["digest"] for name in COMPONENTS},
    }


def finalize_record(
    candidate: dict[str, Any],
    verification: dict[str, Any],
    *,
    previous: dict[str, Any] | None = None,
    bootstrap_without_previous_record: bool = False,
    verified_at: str | None = None,
) -> dict[str, Any]:
    if candidate.get("state") != "candidate_unqualified":
        raise ReleaseRecordError("only a candidate_unqualified record can be finalized")
    observed = verification.get("components", {})
    expected = candidate.get("components", {})
    if set(observed) != set(COMPONENTS):
        raise ReleaseRecordError("verification must cover exactly four components")
    mismatches = [
        name
        for name in COMPONENTS
        if not observed[name].get("matched")
        or observed[name].get("digest") != expected[name].get("digest")
    ]
    if mismatches:
        raise ReleaseRecordError(f"deployed digest verification failed: {', '.join(mismatches)}")
    if previous is None and not bootstrap_without_previous_record:
        raise ReleaseRecordError(
            "missing previous release; first deployment requires explicit bootstrap provenance"
        )
    if previous is not None and bootstrap_without_previous_record:
        raise ReleaseRecordError("bootstrap provenance conflicts with a previous release record")

    final = copy.deepcopy(candidate)
    final["state"] = "deployed_verified"
    final["verified_at"] = verified_at or _utc_now()
    final["deployment_verification"] = copy.deepcopy(verification)
    final["release_process"] = {
        "bootstrap_without_previous_record": bootstrap_without_previous_record,
    }
    if previous is not None:
        if previous.get("state") != "deployed_verified":
            raise ReleaseRecordError("previous release must be deployed_verified")
        final["previous_release"] = {
            "release_id": previous["release_id"],
            "source_commit": previous["source"]["commit"],
            "components": copy.deepcopy(previous["components"]),
        }
    else:
        final["previous_release"] = None
    return final


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ReleaseRecordError(f"{path}: expected a JSON object")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _candidate_command(args: argparse.Namespace) -> None:
    components = parse_component_refs(args.component)
    record = build_candidate(
        release_id=args.release_id,
        source_commit=args.source_commit,
        source_ref=args.source_ref,
        repository=args.repository,
        build_id=args.build_id,
        build_attempt=args.build_attempt,
        build_url=args.build_url,
        components=components,
        compatibility=_load_json(args.compatibility),
    )
    _write_json(args.output, record)
    _write_json(args.terraform_output, terraform_variables(record))


def _finalize_command(args: argparse.Namespace) -> None:
    previous = _load_json(args.previous) if args.previous else None
    final = finalize_record(
        _load_json(args.candidate),
        _load_json(args.verification),
        previous=previous,
        bootstrap_without_previous_record=args.bootstrap_without_previous_record,
    )
    _write_json(args.output, final)


def _terraform_vars_command(args: argparse.Namespace) -> None:
    _write_json(args.output, terraform_variables(_load_json(args.record)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    candidate = commands.add_parser("candidate")
    candidate.add_argument("--release-id", required=True)
    candidate.add_argument("--source-commit", required=True)
    candidate.add_argument("--source-ref", required=True)
    candidate.add_argument("--repository", required=True)
    candidate.add_argument("--build-id", required=True)
    candidate.add_argument("--build-attempt", type=int, required=True)
    candidate.add_argument("--build-url", required=True)
    candidate.add_argument("--compatibility", type=Path, required=True)
    candidate.add_argument("--component", action="append", required=True)
    candidate.add_argument("--output", type=Path, required=True)
    candidate.add_argument("--terraform-output", type=Path, required=True)
    candidate.set_defaults(handler=_candidate_command)

    finalize = commands.add_parser("finalize")
    finalize.add_argument("--candidate", type=Path, required=True)
    finalize.add_argument("--verification", type=Path, required=True)
    finalize.add_argument("--previous", type=Path)
    finalize.add_argument("--bootstrap-without-previous-record", action="store_true")
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(handler=_finalize_command)

    terraform_vars = commands.add_parser(
        "terraform-vars",
        help="derive immutable Terraform digest inputs from an existing release record",
    )
    terraform_vars.add_argument("--record", type=Path, required=True)
    terraform_vars.add_argument("--output", type=Path, required=True)
    terraform_vars.set_defaults(handler=_terraform_vars_command)

    args = parser.parse_args()
    try:
        args.handler(args)
    except ReleaseRecordError as exc:
        raise SystemExit(f"RELEASE RECORD FAILED: {exc}") from exc


if __name__ == "__main__":
    main()
