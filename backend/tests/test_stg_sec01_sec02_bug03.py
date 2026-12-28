"""Regression tests for STG-SEC-01 (disable production docs), STG-SEC-02 (single non-duplicated
security headers), STG-SEC-03 (opt-in HSTS), and STG-BUG-03 (Celery visibility_timeout invariants).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


class _StubEngine:
    def health(self) -> dict[str, Any]:
        return {"ready": True, "device": "cpu"}

    def shutdown(self) -> None:
        return None


def _build_app(tmp_path: Path, *, app_env: str, enable_hsts: bool = False) -> TestClient:
    db_path = tmp_path / f"sec_{app_env}.db"
    cfg = Settings(
        app_env=app_env,  # type: ignore[arg-type]
        database_url=f"sqlite:///{db_path.as_posix()}",
        jwt_secret_key="a-strong-random-test-jwt-secret-key-minimum-32-chars-0001",
        inference_mode="local",
        inference_service_secret="a-strong-random-test-inference-secret-min-32-chars-0002",
        enable_hsts=enable_hsts,
        enable_metrics=False,
    )
    app = create_app(cfg, inference_engine=_StubEngine())
    return TestClient(app, raise_server_exceptions=False)


def test_stg_sec01_docs_available_in_dev_and_disabled_in_production(tmp_path: Path) -> None:
    with _build_app(tmp_path, app_env="development") as dev_client:
        assert dev_client.get("/docs").status_code == 200
        assert dev_client.get("/redoc").status_code == 200
        assert dev_client.get("/openapi.json").status_code == 200

    with _build_app(tmp_path, app_env="production") as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert prod_client.get("/redoc").status_code == 404
        assert prod_client.get("/openapi.json").status_code == 404


def test_stg_sec02_security_headers_non_duplicated_across_status_codes_and_hsts_opt_in(
    tmp_path: Path,
) -> None:
    with _build_app(tmp_path, app_env="production", enable_hsts=False) as c:
        for path, expected_code in (
            ("/health", 200),
            ("/api/v1/candidates", 401),
            ("/nonexistent-route", 404),
        ):
            r = c.get(path)
            assert r.status_code == expected_code
            assert r.headers.get_list("x-frame-options") == ["DENY"]
            assert r.headers.get_list("x-content-type-options") == ["nosniff"]
            assert r.headers.get_list("referrer-policy") == ["strict-origin-when-cross-origin"]
            assert r.headers.get_list("permissions-policy") == ["camera=(), microphone=(), geolocation=()"]
            assert r.headers.get_list("content-security-policy") == ["default-src 'none'; frame-ancestors 'none'"]
            assert "strict-transport-security" not in r.headers

    with _build_app(tmp_path, app_env="production", enable_hsts=True) as c_hsts:
        r = c_hsts.get("/health")
        assert r.status_code == 200
        assert r.headers.get_list("strict-transport-security") == ["max-age=31536000"]


def test_stg_bug03_celery_visibility_timeout_invariants() -> None:
    from backend.app.workers.celery_app import celery_app

    default_cfg = Settings()
    assert default_cfg.celery_task_soft_time_limit_seconds < default_cfg.celery_task_time_limit_seconds
    assert default_cfg.celery_visibility_timeout_seconds > default_cfg.celery_task_time_limit_seconds
    assert default_cfg.celery_visibility_timeout_seconds <= 300  # Not stuck at 3600s!

    transport_opts = celery_app.conf.broker_transport_options
    assert transport_opts["visibility_timeout"] > celery_app.conf.task_time_limit
    assert transport_opts["unacked_restore_throttle"] == 1
    assert 2 <= transport_opts["unacked_restore_interval"] <= 10

    # Reject unsafe visibility_timeout <= task_time_limit (would prematurely duplicate running tasks)
    with pytest.raises(ValueError, match="celery_visibility_timeout_seconds"):
        Settings(
            celery_task_soft_time_limit_seconds=120,
            celery_task_time_limit_seconds=150,
            celery_visibility_timeout_seconds=150,
        )

    # Reject soft_time_limit >= task_time_limit
    with pytest.raises(ValueError, match="celery_task_soft_time_limit_seconds"):
        Settings(
            celery_task_soft_time_limit_seconds=150,
            celery_task_time_limit_seconds=150,
            celery_visibility_timeout_seconds=180,
        )
