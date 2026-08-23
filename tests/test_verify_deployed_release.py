from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence

import pytest

from scripts.release_record import COMPONENTS, build_candidate, parse_component_refs
from scripts.verify_deployed_release import VerificationError, verify_deployed


class FakeGcloud:
    def __init__(self, images: dict[str, str]):
        self.images = images
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = tuple(command)
        self.commands.append(argv)
        resource_name = argv[4]
        suffix = resource_name.removeprefix("bench-")
        component = "scenario_gen" if suffix == "scenario-gen" else suffix
        payload = {"spec": {"template": {"containers": [{"image": self.images[component]}]}}}
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")


def _record():
    components = parse_component_refs(
        [
            f"{name}=registry.example/bench/{name}@sha256:{str(index) * 64}"
            for index, name in enumerate(COMPONENTS)
        ]
    )
    return build_candidate(
        release_id="release-1",
        source_commit="a" * 40,
        source_ref="refs/tags/v1",
        repository="org/repo",
        build_id="1",
        build_attempt=1,
        build_url="https://example.invalid",
        components=components,
        compatibility={},
        protected_environment_enforced=True,
    )


def test_verifier_queries_three_services_and_one_job_and_matches_digests():
    record = _record()
    runner = FakeGcloud({name: record["components"][name]["image"] for name in COMPONENTS})

    result = verify_deployed(
        record,
        project="project",
        region="region",
        prefix="bench",
        runner=runner,
    )

    assert result["all_matched"] is True
    assert len(runner.commands) == 4
    assert runner.commands[2][2:4] == ("jobs", "describe")


def test_verifier_reports_digest_skew_without_trusting_tags():
    record = _record()
    images = {name: record["components"][name]["image"] for name in COMPONENTS}
    images["web"] = f"registry.example/bench/web@sha256:{'f' * 64}"

    result = verify_deployed(
        record,
        project="project",
        region="region",
        prefix="bench",
        runner=FakeGcloud(images),
    )

    assert result["all_matched"] is False
    assert result["components"]["web"]["matched"] is False


def test_verifier_rejects_ambiguous_container_images():
    record = _record()

    class Ambiguous(FakeGcloud):
        def __call__(self, command):
            result = super().__call__(command)
            payload = json.loads(result.stdout)
            payload["status"] = {"containers": [{"image": "other@sha256:" + "e" * 64}]}
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    with pytest.raises(VerificationError, match="expected one"):
        verify_deployed(
            record,
            project="project",
            region="region",
            prefix="bench",
            runner=Ambiguous({name: record["components"][name]["image"] for name in COMPONENTS}),
        )
