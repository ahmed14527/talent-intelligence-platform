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
    redis_socket_timeout_seconds: float = 1.5
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_always_eager: bool = False
    celery_broker_connect_timeout_seconds: float = 2.0
    celery_broker_socket_timeout_seconds: float = 2.0
    # STG-BUG-03: Bounded task limits & visibility_timeout (> task_time_limit) so whole-container SIGKILL
    # redelivers promptly (default 180s instead of 3600s) without prematurely duplicating running tasks.
    celery_task_soft_time_limit_seconds: int = Field(default=120, ge=5, le=3600)
    celery_task_time_limit_seconds: int = Field(default=150, ge=10, le=3600)
    celery_visibility_timeout_seconds: int = Field(default=180, ge=15, le=7200)

    # TLS / HSTS (enable ONLY when serving over verified HTTPS ingress — STG-SEC-03)
    enable_hsts: bool = False
    hsts_max_age_seconds: int = Field(default=31536000, ge=300)

    # Distributed Rate Limiting & Trusted Proxies (F-14)
    rate_limit_backend: Literal["redis", "memory"] = "memory"
    rate_limit_auth_per_minute: int = 30
    rate_limit_fail_closed_in_prod: bool = True
    trusted_proxies: str = "127.0.0.1/32,::1/128"

    # Malware Scanning (F-11)
    clamav_enabled: bool = False
    clamav_host: str = "127.0.0.1"
    clamav_port: int = 3310
    clamav_timeout_seconds: float = 10.0

    # ML & Inference (F-10)
    model_registry_dir: Path = Path("./models_store")
    mlflow_tracking_uri: str = "file:./mlruns"
    inference_mode: Literal["local", "remote"] = "local"
    inference_service_url: str = "http://localhost:8001"
    inference_service_secret: str = Field(
        default="dev-only-inference-service-secret-replace-in-prod-000000",
        min_length=32,
    )
    inference_service_token_ttl_seconds: int = 60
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
        if self.celery_task_soft_time_limit_seconds >= self.celery_task_time_limit_seconds:
            raise ValueError(
                "celery_task_soft_time_limit_seconds must be strictly less than celery_task_time_limit_seconds."
            )
        if self.celery_visibility_timeout_seconds <= self.celery_task_time_limit_seconds:
            raise ValueError(
                "celery_visibility_timeout_seconds must exceed celery_task_time_limit_seconds "
                "to prevent premature duplicate delivery of legitimately running tasks."
            )
        if self.app_env == "production":
            if (
                "dev-only" in self.jwt_secret_key.lower()
                or "change_me" in self.jwt_secret_key.lower()
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be set to a strong unique secret in production."
                )
            if self.inference_mode == "remote" and (
                "dev-only" in self.inference_service_secret.lower()
                or "change_me" in self.inference_service_secret.lower()
            ):
                raise ValueError(
                    "INFERENCE_SERVICE_SECRET must be set to a strong unique secret in production."
                )
            if self.debug:
                raise ValueError("DEBUG must be False in production.")
        return self

    @property
    def trusted_proxies_list(self) -> list[str]:
        return [p.strip() for p in self.trusted_proxies.split(",") if p.strip()]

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
