"""Application configuration powered by Pydantic Settings.

All sensitive settings must be supplied via environment variables in production.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Talent Intelligence Platform"
    app_version: str = "1.0.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    # Security
    jwt_secret_key: str = Field(
        default="dev-only-insecure-secret-key-change-before-production-000000000",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 14
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    rate_limit_requests_per_minute: int = 120
    max_upload_size_bytes: int = 5 * 1024 * 1024  # 5 MiB
    allowed_upload_extensions: str = ".pdf,.docx,.txt"
    upload_storage_dir: Path = Path("./artifacts/uploads")

    # Database
    database_url: str = "sqlite:///./tip_dev.db"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_always_eager: bool = True

    # ML & Inference
    model_registry_dir: Path = Path("./models_store")
    mlflow_tracking_uri: str = "file:./mlruns"
    inference_mode: Literal["local", "remote"] = "local"
    inference_service_url: str = "http://localhost:8001"
    inference_device: str = "auto"
    inference_max_batch_size: int = 32
    inference_timeout_seconds: float = 15.0
    embedding_cache_ttl_seconds: int = 3600
    embedding_cache_max_items: int = 2048

    # Observability
    enable_metrics: bool = True
    otel_enabled: bool = False
    otel_service_name: str = "talent-intelligence-backend"
    otel_exporter_otlp_endpoint: str = "http://localhost:4318"

    # Bounded query / API safety limits
    default_page_size: int = 20
    max_page_size: int = 100
    max_batch_match_items: int = 50
    max_ranking_candidates: int = 100

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def validate_production_secrets(self) -> Settings:
        if self.app_env == "production":
            if (
                "dev-only" in self.jwt_secret_key.lower()
                or "change_me" in self.jwt_secret_key.lower()
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong unique secret in production."
                )
            if self.debug:
                raise ValueError("DEBUG must be False in production.")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_upload_extensions_set(self) -> set[str]:
        return {
            ext.strip().lower()
            for ext in self.allowed_upload_extensions.split(",")
            if ext.strip()
        }


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
