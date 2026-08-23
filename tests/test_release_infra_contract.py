from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOUDRUN = (ROOT / "infra" / "cloudrun.tf").read_text(encoding="utf-8")


def test_runtime_images_are_digest_bound_not_tag_bound():
    assert 'variable "image_tag"' not in CLOUDRUN
    assert ":${var.image_tag}" not in CLOUDRUN
    for component in ("api", "orchestrator", "scenario_gen", "web"):
        assert f"@${{var.image_digests.{component}}}" in CLOUDRUN


def test_service_enablement_requires_all_four_valid_digests():
    assert "release_image_digests_valid" in CLOUDRUN
    assert CLOUDRUN.count("condition     = local.release_image_digests_valid") == 4
    assert "^sha256:[0-9a-f]{64}$" in CLOUDRUN


def test_live_quota_scales_explicitly_with_orchestrator_instances():
    assert "max_instance_count = var.orchestrator_max_instances" in CLOUDRUN
    assert 'name  = "GOVERNOR_LIVE_CAP"' in CLOUDRUN
    assert 'value = "3"' in CLOUDRUN
