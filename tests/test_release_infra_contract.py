from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOUDRUN = (ROOT / "infra" / "cloudrun.tf").read_text(encoding="utf-8")
CI_WORKFLOW = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
WORKFLOW = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
STORAGE = (ROOT / "infra" / "storage.tf").read_text(encoding="utf-8")
RECORD_SCRIPT = (ROOT / "scripts" / "release_record.py").read_text(encoding="utf-8")


def test_runtime_images_are_digest_bound_not_tag_bound():
    assert 'variable "image_tag"' not in CLOUDRUN
    assert ":${var.image_tag}" not in CLOUDRUN
    for component in ("api", "orchestrator", "scenario_gen", "web"):
        assert f"@${{var.image_digests.{component}}}" in CLOUDRUN


def test_service_enablement_requires_all_four_valid_digests():
    assert "release_image_digests_valid" in CLOUDRUN
    assert CLOUDRUN.count("condition     = local.release_image_digests_valid") == 4
    assert "^sha256:[0-9a-f]{64}$" in CLOUDRUN
    assert "toset(keys(var.image_digests))" in CLOUDRUN
    assert '== toset(["api", "orchestrator", "scenario_gen", "web"])' in CLOUDRUN


def test_ci_uses_the_same_format_scope_as_release_preflight():
    assert "uvx ruff format --check libs services scripts tests" in CI_WORKFLOW


def test_ci_fetches_preservation_branch_before_unit_tests():
    fetch = CI_WORKFLOW.index(
        "git fetch --no-tags --depth=1 origin "
        "refs/heads/wip/preserve-20260823-pre-remediation:"
        "refs/heads/wip/preserve-20260823-pre-remediation"
    )
    pytest = CI_WORKFLOW.index('uv run pytest -m "not integration" -q')
    assert fetch < pytest


def test_live_quota_scales_explicitly_with_orchestrator_instances():
    assert "max_instance_count = var.orchestrator_max_instances" in CLOUDRUN
    assert 'name  = "GOVERNOR_LIVE_CAP"' in CLOUDRUN
    assert 'value = "3"' in CLOUDRUN


def test_repository_has_one_digest_bound_release_pipeline():
    assert not (ROOT / "cloudbuild.yaml").exists()
    assert not (ROOT / "cloudbuild-orchestrator.yaml").exists()
    assert "steps.identity.outputs.image_tag" in WORKFLOW
    assert ":latest" not in WORKFLOW
    assert "-var image_tag" not in WORKFLOW
    assert WORKFLOW.count("outputs.digest") == 4


def test_release_pipeline_verifies_before_publishing_record():
    verify = WORKFLOW.index("verify_deployed_release.py")
    finalize = WORKFLOW.index("release_record.py finalize")
    publish = WORKFLOW.index("Publish immutable release record")
    assert verify < finalize < publish
    assert "--if-generation-match=0" in WORKFLOW
    assert "versioning {" in STORAGE
    assert "enabled = true" in STORAGE


def test_release_records_are_isolated_from_artifact_expiry():
    release_bucket = STORAGE.split(
        'resource "google_storage_bucket" "release_records"', maxsplit=1
    )[1]
    assert "lifecycle_rule" not in release_bucket
    assert "versioning {" in release_bucket
    assert "gemini-live-eval-releases-account-pocs" in WORKFLOW


def test_release_pipeline_serializes_and_guards_pointer_updates():
    assert "group: production-release" in WORKFLOW
    assert "cancel-in-progress: false" in WORKFLOW
    assert "previous-latest-generation.txt" in WORKFLOW
    assert '--if-generation-match="$previous_generation"' in WORKFLOW
    assert "--bootstrap-without-previous-record" in WORKFLOW


def test_release_pipeline_guards_unprotected_production_before_checkout():
    verify_job = WORKFLOW.split("  verify-release-ready:", maxsplit=1)[1].split(
        "  build-push:", maxsplit=1
    )[0]
    guard = verify_job.index("Enforce production approval boundary")
    checkout = verify_job.index("actions/checkout@v4")
    assert guard < checkout
    assert "unprotected_environment_waiver:" in WORKFLOW
    waiver_input = WORKFLOW.split("unprotected_environment_waiver:", maxsplit=1)[1]
    assert "default: false" in waiver_input.split("env:", maxsplit=1)[0]
    assert "PRODUCTION_ENVIRONMENT_PROTECTED=true" in verify_job
    assert "unprotected_environment_waiver=true" in verify_job
    assert "scope=one_release_only" in verify_job
    assert "automated_gates_waived=false" in verify_job
    assert 'approval_actor=os.environ.get("GITHUB_ACTOR")' in RECORD_SCRIPT
    assert "approved_at=_utc_now() if args.unprotected_environment_waiver else None" in (
        RECORD_SCRIPT
    )


def test_release_preflight_installs_workspace_and_fetches_history_before_verification():
    verify_job = WORKFLOW.split("  verify-release-ready:", maxsplit=1)[1].split(
        "  build-push:", maxsplit=1
    )[0]
    fetch = verify_job.index(
        "git fetch --no-tags --depth=1 origin "
        "refs/heads/wip/preserve-20260823-pre-remediation:"
        "refs/heads/wip/preserve-20260823-pre-remediation"
    )
    sync = verify_job.index("uv sync --frozen --all-packages")
    preflight = verify_job.index("make verify-release-ready")
    assert fetch < sync < preflight


def test_release_pipeline_refuses_destructive_plan_before_apply():
    plan = WORKFLOW.index("Terraform init and plan exact digests")
    upload = WORKFLOW.index("Upload pre-apply Terraform plan evidence")
    apply = WORKFLOW.index("Apply exact digests")
    assert plan < upload < apply
    assert 'index("delete")' in WORKFLOW
    assert "Destructive Terraform action" in WORKFLOW
    assert "actions=\\(.change.actions | tojson)" in WORKFLOW
    assert '-var="orchestrator_min_instances=0"' in WORKFLOW


def test_release_plan_artifacts_are_sanitized_and_raw_plan_is_ephemeral():
    assert 'raw_plan_json="$(mktemp)"' in WORKFLOW
    assert 'chmod 600 "$raw_plan_json"' in WORKFLOW
    assert "trap 'rm -f \"$raw_plan_json\"' EXIT ERR" in WORKFLOW
    assert 'terraform -chdir=infra show -json tfplan > "$raw_plan_json"' in WORKFLOW
    assert "terraform show " not in WORKFLOW
    assert "terraform-plan-evidence.json" in WORKFLOW
    assert "terraform-plan.txt" in WORKFLOW
    assert "terraform-plan.json" not in WORKFLOW
    artifact_paths = [
        block.split("if-no-files-found:", maxsplit=1)[0]
        for block in WORKFLOW.split("uses: actions/upload-artifact@v4")[1:]
    ]
    assert all("infra/tfplan" not in block for block in artifact_paths)
    assert all("raw_plan_json" not in block for block in artifact_paths)
    assert "raw show output is forbidden" in WORKFLOW
