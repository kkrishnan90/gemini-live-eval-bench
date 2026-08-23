from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import launch_audio_qualification, launch_perturbation_qualification
from scripts.qualification_safety import (
    COMPONENTS,
    QualificationSafetyError,
    load_verified_release,
    validate_api_base,
)


def release_record(source_commit: str) -> dict:
    return {
        "schema_version": 1,
        "release_id": "github-123-1",
        "state": "deployed_verified",
        "source": {
            "commit": source_commit,
            "dirty": False,
            "remotely_fetchable": True,
        },
        "build": {
            "id": "123",
            "url": "https://example.invalid/runs/123",
        },
        "components": {
            name: {
                "image": f"registry.example/bench/{name}@sha256:{digest_char * 64}",
                "digest": f"sha256:{digest_char * 64}",
            }
            for name, digest_char in zip(COMPONENTS, "abcd", strict=True)
        },
    }


def write_record(path: Path, source_commit: str) -> Path:
    path.write_text(json.dumps(release_record(source_commit)), encoding="utf-8")
    return path


def test_verified_release_binds_local_head_and_all_component_digests(tmp_path: Path) -> None:
    record_path = write_record(tmp_path / "release.json", "a" * 40)

    _, provenance = load_verified_release(
        record_path,
        git_runner=lambda argv: "a" * 40,
    )

    assert provenance["release_id"] == "github-123-1"
    assert provenance["source_commit"] == "a" * 40
    assert set(provenance["components"]) == set(COMPONENTS)
    assert all(
        value["image"].endswith(f"@{value['digest']}")
        for value in provenance["components"].values()
    )


def test_verified_release_refuses_source_mismatch(tmp_path: Path) -> None:
    record_path = write_record(tmp_path / "release.json", "a" * 40)

    with pytest.raises(QualificationSafetyError, match="does not match"):
        load_verified_release(record_path, git_runner=lambda argv: "b" * 40)


@pytest.mark.parametrize(
    "mutation",
    [
        {"state": "candidate_unqualified"},
        {"source": {"commit": "a" * 40, "dirty": True, "remotely_fetchable": True}},
        {"components": {}},
    ],
)
def test_verified_release_refuses_unverified_or_incomplete_records(
    tmp_path: Path,
    mutation: dict,
) -> None:
    record = release_record("a" * 40)
    record.update(mutation)
    path = tmp_path / "release.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(QualificationSafetyError):
        load_verified_release(path, git_runner=lambda argv: "a" * 40)


@pytest.mark.parametrize("value", ["prod.example", "file:///tmp/api", "https://x.test?q=1"])
def test_api_base_must_be_an_explicit_http_origin(value: str) -> None:
    with pytest.raises(QualificationSafetyError):
        validate_api_base(value)


def test_clean_launcher_defaults_to_dry_run_and_never_calls_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    record = write_record(tmp_path / "release.json", head)

    def forbidden(*args, **kwargs):
        raise AssertionError("HTTP execution must not occur without --yes")

    monkeypatch.setattr(launch_audio_qualification, "execute_requests", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_audio_qualification.py",
            "--api-base",
            "https://api.example.invalid",
            "--release-record",
            str(record),
            "--suffix",
            "fixed",
        ],
    )

    launch_audio_qualification.main()

    output = json.loads(capsys.readouterr().out)
    assert output["dry_run"] is True
    assert [request["path"] for request in output["requests"]][-1] == "/runs?launch=true"
    metadata = output["requests"][-1]["json"]["metadata"]
    assert metadata["evidence_grade"] == "not_variance_grade"
    assert metadata["release_verdict_authority"] is False
    assert metadata["release_provenance"]["source_commit"] == head


def test_perturbation_launcher_defaults_to_dry_run_and_marks_k1_as_superseded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    record = write_record(tmp_path / "release.json", head)

    def forbidden(*args, **kwargs):
        raise AssertionError("HTTP execution must not occur without --yes")

    monkeypatch.setattr(launch_perturbation_qualification, "execute_run", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_perturbation_qualification.py",
            "--api-base",
            "https://api.example.invalid",
            "--release-record",
            str(record),
            "--scenario-id",
            "scenario-1",
            "--agent-config-id",
            "agent-1",
            "--clean-baseline-run",
            "clean-1",
            "--suffix",
            "fixed",
        ],
    )

    launch_perturbation_qualification.main()

    output = json.loads(capsys.readouterr().out)
    run = output["request"]["json"]
    assert output["dry_run"] is True
    assert run["k_perturbed"] == 1
    assert run["metadata"]["evidence_grade"] == "not_variance_grade"
    assert run["metadata"]["superseded_by"] == "stage2_paired_seed_matrix_k_gte_3"
