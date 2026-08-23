"""Compare authoritative Cloud Run image digests with a release record."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

COMPONENTS = ("api", "orchestrator", "scenario_gen", "web")
_DIGEST_RE = re.compile(r"@(?P<digest>sha256:[0-9a-f]{64})$")


class VerificationError(RuntimeError):
    """The deployed state could not be verified exactly."""


class Runner(Protocol):
    def __call__(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]: ...


def _subprocess_runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv plus validated identifiers
        list(command),
        check=False,
        text=True,
        capture_output=True,
    )


def _container_images(value: Any) -> list[str]:
    images: list[str] = []
    if isinstance(value, dict):
        containers = value.get("containers")
        if isinstance(containers, list):
            images.extend(
                str(container["image"])
                for container in containers
                if isinstance(container, dict) and container.get("image")
            )
        for child in value.values():
            images.extend(_container_images(child))
    elif isinstance(value, list):
        for child in value:
            images.extend(_container_images(child))
    return images


def _describe(
    *,
    component: str,
    project: str,
    region: str,
    prefix: str,
    runner: Runner,
) -> str:
    resource_type = "jobs" if component == "scenario_gen" else "services"
    suffix = "scenario-gen" if component == "scenario_gen" else component
    command = (
        "gcloud",
        "run",
        resource_type,
        "describe",
        f"{prefix}-{suffix}",
        f"--project={project}",
        f"--region={region}",
        "--format=json",
    )
    result = runner(command)
    if result.returncode != 0:
        raise VerificationError(
            f"{component}: gcloud describe failed: {(result.stderr or result.stdout).strip()}"
        )
    payload = json.loads(result.stdout)
    images = sorted(set(_container_images(payload)))
    if len(images) != 1:
        raise VerificationError(f"{component}: expected one deployed container image, got {images}")
    return images[0]


def verify_deployed(
    record: dict[str, Any],
    *,
    project: str,
    region: str,
    prefix: str,
    runner: Runner = _subprocess_runner,
) -> dict[str, Any]:
    expected = record.get("components", {})
    if set(expected) != set(COMPONENTS):
        raise VerificationError("release record must contain exactly four components")
    observed: dict[str, dict[str, Any]] = {}
    for component in COMPONENTS:
        image = _describe(
            component=component,
            project=project,
            region=region,
            prefix=prefix,
            runner=runner,
        )
        match = _DIGEST_RE.search(image)
        digest = match.group("digest") if match else None
        observed[component] = {
            "image": image,
            "digest": digest,
            "matched": digest == expected[component].get("digest"),
        }
    return {
        "schema_version": 1,
        "release_id": record.get("release_id"),
        "project": project,
        "region": region,
        "components": observed,
        "all_matched": all(item["matched"] for item in observed.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding="utf-8"))
    try:
        verification = verify_deployed(
            record,
            project=args.project,
            region=args.region,
            prefix=args.prefix,
        )
    except VerificationError as exc:
        raise SystemExit(f"DEPLOYED RELEASE VERIFICATION FAILED: {exc}") from exc
    print(json.dumps(verification, indent=2, sort_keys=True))
    if not verification["all_matched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
