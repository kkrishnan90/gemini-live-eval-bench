from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOUDRUN = (ROOT / "infra" / "cloudrun.tf").read_text(encoding="utf-8")
STORAGE = (ROOT / "infra" / "storage.tf").read_text(encoding="utf-8")
RECORD_SCRIPT = (ROOT / "scripts" / "release_record.py").read_text(encoding="utf-8")
CLOUDBUILD = (ROOT / "cloudbuild.yaml").read_text(encoding="utf-8")
GCLOUDIGNORE = (ROOT / ".gcloudignore").read_text(encoding="utf-8")
PLAN_SCRIPT = (ROOT / "scripts" / "release_plan.sh").read_text(encoding="utf-8")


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


def test_live_quota_scales_explicitly_with_orchestrator_instances():
    assert "max_instance_count = var.orchestrator_max_instances" in CLOUDRUN
    assert 'name  = "GOVERNOR_LIVE_CAP"' in CLOUDRUN
    assert 'value = "3"' in CLOUDRUN


def test_github_actions_workflows_are_gone():
    assert not (ROOT / ".github" / "workflows").exists()


def test_cloud_build_builds_exactly_the_four_deployables_without_local_docker():
    for component in ("api", "orchestrator", "scenario-gen", "web"):
        assert f"/{component}:" in CLOUDBUILD
    assert CLOUDBUILD.count("-f, ") == 4
    assert ":latest" not in CLOUDBUILD
    assert "${_IMAGE_TAG}" in CLOUDBUILD


def test_source_uploads_cannot_leak_credentials_or_secrets():
    blocked = GCLOUDIGNORE.splitlines()
    assert "credentials.json" in blocked
    assert ".env" in blocked
    assert "*.pem" in blocked
    assert any(line.startswith(".git/") for line in blocked)


def test_release_plan_refuses_destructive_plans_before_apply():
    init = PLAN_SCRIPT.index("init -input=false")
    plan = PLAN_SCRIPT.index("plan -input=false")
    show = PLAN_SCRIPT.index("show -json tfplan")
    guard = PLAN_SCRIPT.index("destroy/replacement actions detected")
    apply_hint = PLAN_SCRIPT.index("Plan OK (no destructive actions)")
    assert init < plan < show < guard < apply_hint
    assert 'index("delete")' in PLAN_SCRIPT
    assert '-var="orchestrator_min_instances=0"' in PLAN_SCRIPT


def test_raw_plan_json_is_ephemeral_and_evidence_is_sanitized():
    assert 'raw_plan_json="$(mktemp)"' in PLAN_SCRIPT
    assert 'chmod 600 "$raw_plan_json"' in PLAN_SCRIPT
    assert "trap 'rm -f \"$raw_plan_json\"' EXIT ERR" in PLAN_SCRIPT
    assert "terraform-plan-evidence.json" in PLAN_SCRIPT
    assert "terraform-plan.txt" in PLAN_SCRIPT
    assert "terraform-plan.json" not in PLAN_SCRIPT
    assert "raw show output is forbidden" in PLAN_SCRIPT


def test_release_records_are_isolated_from_artifact_expiry():
    release_bucket = STORAGE.split(
        'resource "google_storage_bucket" "release_records"', maxsplit=1
    )[1]
    assert "lifecycle_rule" not in release_bucket
    assert "versioning {" in release_bucket
