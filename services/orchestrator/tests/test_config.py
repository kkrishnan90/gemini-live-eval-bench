"""Operational settings: Vertex/ADC aliases and Live-simulator rollout gate."""

from orchestrator.config import OrchestratorSettings


def test_vertex_settings_accept_cloud_run_environment_names():
    settings = OrchestratorSettings(
        GOOGLE_CLOUD_PROJECT="account-pocs",
        GOOGLE_CLOUD_LOCATION="us-central1",
        SIMULATOR_LIVE_ENABLED="true",
    )
    assert settings.project == "account-pocs"
    assert settings.vertex_location == "us-central1"
    assert settings.simulator_live_enabled is True


def test_live_simulator_feature_is_off_by_default():
    assert OrchestratorSettings().simulator_live_enabled is False
