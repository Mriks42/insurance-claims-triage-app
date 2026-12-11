"""Settings shared by the API, worker and seed. Read from the environment, then `.env`, then `data/.env`.

The Anthropic key is a SecretStr: it is never printed, logged or returned by any endpoint.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Later files win, and real environment variables win over both: root .env beats data/.env.
    model_config = SettingsConfigDict(env_file=("data/.env", ".env"), extra="ignore")

    # Database: the app role cannot see the truth schema; only the seed/simulator use the truth role.
    database_url: str = "postgresql+psycopg://triage_app:triage_app@localhost:5433/triage"
    truth_database_url: str | None = None
    owner_database_url: str | None = None  # migrations and seed resets only

    scorer_url: str = "http://localhost:8001"

    # LLM: provider "template" (or a missing key) uses deterministic templates instead of Claude.
    llm_provider: Literal["anthropic", "template"] = "anthropic"
    llm_model: str = "claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None
    llm_concurrency: int = 8

    jwt_secret: SecretStr = SecretStr("local-dev-only-secret-change-me-in-production")
    jwt_hours: int = 8
    demo_mode: bool = True
    # bearer token for machine intake (the future phone agent files claims with source=phone)
    intake_service_token: SecretStr | None = None
    cors_origins: str = "http://localhost:5173,http://localhost:8080"

    # Seeding
    seed_data_path: str = "data/fraud_oracle.csv"
    seed_cache_dir: str = "data/cache"
    artifacts_dir: str = "ml/artifacts"
    arrival_interval_minutes: int = 180  # held-back late claims are released one per interval

    @property
    def llm_enabled(self) -> bool:
        return (
            self.llm_provider == "anthropic"
            and self.anthropic_api_key is not None
            and bool(self.anthropic_api_key.get_secret_value().strip())
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
