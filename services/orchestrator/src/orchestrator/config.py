"""Orchestrator settings (env-driven; local defaults match docker-compose)."""

from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["OrchestratorSettings"]


class OrchestratorSettings(BaseSettings):
    """Env-configured wiring for the orchestrator process."""

    model_config = SettingsConfigDict(env_prefix="ORCH_", extra="ignore")

    database_url: str = Field(
        default="postgresql+asyncpg://eval:eval@localhost:5432/eval",
        validation_alias=AliasChoices("ORCH_DATABASE_URL", "DATABASE_URL"),
    )
    db_password: str | None = Field(
        default=None, validation_alias=AliasChoices("ORCH_DB_PASSWORD", "DB_PASSWORD")
    )
    project: str = Field(
        default="account-pocs",
        validation_alias=AliasChoices("ORCH_PROJECT", "GOOGLE_CLOUD_PROJECT"),
    )
    vertex_location: str = Field(
        default="us-central1",
        validation_alias=AliasChoices(
            "ORCH_VERTEX_LOCATION",
            "LIVE_API_LOCATION",
            "GOOGLE_CLOUD_LOCATION",
        ),
    )
    trials_topic: str = "gemini-live-eval-trials"
    trials_subscription: str = "gemini-live-eval-trials-worker"
    governor_live_cap: int = 3
    governor_trial_cap: int = 3
    governor_gemini_qpm: int = 60
    governor_tts_qps: int = 10
    simulator_live_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "ORCH_SIMULATOR_LIVE_ENABLED",
            "SIMULATOR_LIVE_ENABLED",
        ),
    )

    @property
    def effective_database_url(self) -> str:
        """database_url with the separately-delivered secret merged in
        (Cloud Run passes DB_PASSWORD from Secret Manager; the URL itself
        carries no password)."""
        url = self.database_url
        if self.db_password and "@" in url:
            scheme, rest = url.split("://", 1)
            creds, host = rest.split("@", 1)
            if ":" not in creds:
                from urllib.parse import quote

                return f"{scheme}://{creds}:{quote(self.db_password, safe='')}@{host}"
        return url

    @property
    def subscription_path(self) -> str:
        return f"projects/{self.project}/subscriptions/{self.trials_subscription}"
