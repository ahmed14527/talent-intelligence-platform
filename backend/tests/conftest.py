"""Pytest fixtures for Backend API, RBAC, Tenant Isolation, Concurrency, and ML Integration tests."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.base import Base
from backend.app.database.session import init_db_engine
from backend.app.main import create_app
from backend.app.workers.celery_app import celery_app
from backend.app.workers.tasks import set_worker_engine
from ml.inference.engine import InferenceEngine
from ml.training.train import (
    train_career_path_model,
    train_matching_model,
    train_ranking_model,
    train_skill_gap_model,
)


@pytest.fixture(scope="session")
def trained_registry_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train fast deterministic PyTorch models (all 4) once per test session."""
    root = tmp_path_factory.mktemp("ml_session")
    data_dir = root / "data"
    registry_dir = root / "models_store"
    data_cfg = {
        "processed_dir": str(data_dir),
        "seed": 7,
        "num_candidates": 60,
        "num_jobs": 20,
        "candidates_per_job": 8,
    }
    train_matching_model(
        {
            "model_type": "matching",
            "version": "v1",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 7,
            "registry_dir": str(registry_dir),
            "data": data_cfg,
            "model": {
                "vocab_size": 512,
                "max_length": 48,
                "d_model": 32,
                "nhead": 4,
                "num_layers": 1,
                "dim_feedforward": 64,
                "embedding_dim": 32,
            },
            "training": {"device": "cpu", "amp": False, "epochs": 2, "batch_size": 16, "learning_rate": 2e-3},
            "mlflow": {"enabled": False},
        }
    )
    train_ranking_model(
        {
            "model_type": "ranking",
            "version": "v1",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 7,
            "registry_dir": str(registry_dir),
            "data": data_cfg,
            "model": {"ranking_mode": "listwise", "hidden_dims": [32, 16]},
            "training": {"device": "cpu", "epochs": 3, "batch_size": 8, "learning_rate": 3e-3},
            "mlflow": {"enabled": False},
        }
    )
    train_skill_gap_model(
        {
            "model_type": "skill_gap",
            "version": "v1",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 7,
            "registry_dir": str(registry_dir),
            "data": data_cfg,
            "model": {"hidden_dim": 48},
            "training": {"device": "cpu", "epochs": 3, "batch_size": 32, "learning_rate": 3e-3},
            "mlflow": {"enabled": False},
        }
    )
    train_career_path_model(
        {
            "model_type": "career_path",
            "version": "v1",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 7,
            "registry_dir": str(registry_dir),
            "data": data_cfg,
            "model": {"hidden_dim": 48},
            "training": {"device": "cpu", "epochs": 3, "batch_size": 16, "learning_rate": 4e-3},
            "mlflow": {"enabled": False},
        }
    )
    return registry_dir


@pytest.fixture(scope="session")
def shared_inference_engine(trained_registry_dir: Path) -> Generator[InferenceEngine, None, None]:
    engine = InferenceEngine(registry_dir=trained_registry_dir, device="cpu", max_batch_size=8)
    engine.load_all_available()
    set_worker_engine(engine)
    yield engine
    set_worker_engine(None)
    engine.shutdown()


@pytest.fixture()
def client(
    tmp_path: Path,
    trained_registry_dir: Path,
    shared_inference_engine: InferenceEngine,
) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "test_tip.db"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key="test-secret-key-at-least-32-characters-long-99999",
        model_registry_dir=trained_registry_dir,
        upload_storage_dir=tmp_path / "uploads",
        celery_task_always_eager=True,
        rate_limit_requests_per_minute=1000,
    )
    db_engine = init_db_engine(settings.database_url)
    Base.metadata.create_all(bind=db_engine)
    prev_eager = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    app = create_app(settings=settings, inference_engine=shared_inference_engine)
    with TestClient(app) as c:
        yield c
    celery_app.conf.task_always_eager = prev_eager
    db_engine.dispose()


def register_tenant(
    client: TestClient, *, email: str, password: str, full_name: str, org_name: str
) -> dict:
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
            "full_name": full_name,
            "organization_name": org_name,
        },
    )
    assert resp.status_code == 201, resp.text
    body: dict = resp.json()
    return body


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
