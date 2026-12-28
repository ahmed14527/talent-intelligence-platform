"""Concurrency and outage behaviour that only real PostgreSQL and Redis can demonstrate.

Run with disposable services only (the schema is dropped and recreated):

    TEST_POSTGRES_URL=postgresql+psycopg://user:pass@127.0.0.1:55432/tip_test
    TEST_REDIS_URL=redis://127.0.0.1:56379/0
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url

from backend.app.core.config import Settings
from backend.app.database.base import Base
from backend.app.database.session import get_session_factory
from backend.app.main import create_app
from backend.app.models import MatchingResult, Membership, RefreshToken
from backend.app.workers import maintenance
from backend.tests.conftest import auth_headers, register_tenant

PG_URL = os.getenv("TEST_POSTGRES_URL", "")
REDIS_URL = os.getenv("TEST_REDIS_URL", "")
REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not (PG_URL and REDIS_URL), reason="TEST_POSTGRES_URL and TEST_REDIS_URL are not set"
)


def _alembic(*args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "alembic", "-c", "backend/alembic.ini", *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": PG_URL},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _run_alembic(*args: str) -> None:
    proc = _alembic(*args)
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, output


@pytest.fixture(scope="module")
def migrated() -> None:
    name = make_url(PG_URL).database or ""
    assert "test" in name, f"Refusing to reset database {name!r}: its name must contain 'test'"
    _run_alembic("upgrade", "head")
    _run_alembic("downgrade", "base")
    # Replicas starting together must not corrupt or fail each other's migration
    replicas = [_alembic("upgrade", "head") for _ in range(3)]
    for replica in replicas:
        output, _ = replica.communicate(timeout=120)
        assert replica.returncode == 0, output


@pytest.fixture()
def pg_client(
    migrated: None, tmp_path: Path, shared_inference_engine: Any, trained_registry_dir: Path
) -> Generator[TestClient, None, None]:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        database_url=PG_URL,
        redis_url=REDIS_URL,
        rate_limit_backend="redis",
        rate_limit_auth_per_minute=1000,
        rate_limit_requests_per_minute=1000,
        jwt_secret_key="integration-secret-key-at-least-32-characters",
        model_registry_dir=trained_registry_dir,
        upload_storage_dir=tmp_path / "uploads",
    )
    app = create_app(cfg, inference_engine=shared_inference_engine)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture()
def owner(pg_client: TestClient) -> dict[str, Any]:
    uid = uuid.uuid4().hex[:8]
    reg = register_tenant(
        pg_client,
        email=f"owner-{uid}@pg.ai",
        password="Password!12345",
        full_name="Owner",
        org_name=f"PG {uid}",
    )
    return {**reg, "hdrs": auth_headers(reg["access_token"])}


def _invite(client: TestClient, owner: dict, role: str) -> dict[str, Any]:
    email = f"{role}-{uuid.uuid4().hex[:8]}@pg.ai"
    token = client.post(
        "/api/v1/organizations/invitations",
        json={"email": email, "role": role},
        headers=owner["hdrs"],
    ).json()["invitation_token"]
    reg = client.post(
        "/api/v1/organizations/invitations/register",
        json={"token": token, "full_name": role, "password": "Password!12345"},
    ).json()
    members = client.get("/api/v1/organizations/members", headers=owner["hdrs"]).json()
    membership = next(m["id"] for m in members if m["email"] == email)
    return {**reg, "membership_id": membership, "hdrs": auth_headers(reg["access_token"])}


def _race(*calls: Callable[[], Any]) -> list[int]:
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return sorted(f.result().status_code for f in [pool.submit(c) for c in calls])


def _entities(client: TestClient, owner: dict) -> tuple[str, str]:
    cid = client.post(
        "/api/v1/candidates",
        json={"full_name": "Ada", "skills": [{"raw_name": "Python"}]},
        headers=owner["hdrs"],
    ).json()["id"]
    jid = client.post(
        "/api/v1/jobs",
        json={"title": "Engineer", "requirements": [{"raw_skill": "Python"}]},
        headers=owner["hdrs"],
    ).json()["id"]
    return cid, jid


def test_migrated_schema_matches_the_models(migrated: None) -> None:
    engine = create_engine(PG_URL)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == []


def test_racing_refresh_and_member_removal_leaves_no_live_session(
    pg_client: TestClient, owner: dict
) -> None:
    for _ in range(5):
        bob = _invite(pg_client, owner, "viewer")
        _race(
            lambda b=bob: pg_client.post(
                "/api/v1/auth/refresh", json={"refresh_token": b["refresh_token"]}
            ),
            lambda b=bob: pg_client.delete(
                f"/api/v1/organizations/members/{b['membership_id']}", headers=owner["hdrs"]
            ),
        )
        with get_session_factory()() as db:
            live = db.scalar(
                select(func.count(RefreshToken.id)).where(
                    RefreshToken.user_id == uuid.UUID(bob["user_id"]),
                    RefreshToken.revoked_at.is_(None),
                )
            )
        assert live == 0


def test_racing_role_change_and_removal_have_one_consistent_outcome(
    pg_client: TestClient, owner: dict
) -> None:
    for _ in range(5):
        bob = _invite(pg_client, owner, "viewer")
        url = f"/api/v1/organizations/members/{bob['membership_id']}"
        codes = _race(
            lambda u=url: pg_client.patch(
                f"{u}/role", json={"role": "recruiter"}, headers=owner["hdrs"]
            ),
            lambda u=url: pg_client.delete(u, headers=owner["hdrs"]),
        )
        assert codes[0] == 200 and all(c in (200, 404, 409) for c in codes), codes


def test_concurrent_ownership_transfers_leave_exactly_one_owner(
    pg_client: TestClient, owner: dict
) -> None:
    targets = [_invite(pg_client, owner, "admin")["user_id"] for _ in range(3)]
    codes = _race(
        *[
            lambda t=t: pg_client.post(
                "/api/v1/organizations/ownership/transfer",
                json={"target_user_id": t},
                headers=owner["hdrs"],
            )
            for t in targets
        ]
    )
    assert codes.count(200) == 1, codes
    with get_session_factory()() as db:
        owners = db.scalar(
            select(func.count(Membership.id)).where(
                Membership.organization_id == uuid.UUID(owner["organization_id"]),
                Membership.role == "owner",
            )
        )
    assert owners == 1


def test_concurrent_identical_requests_create_one_result(
    pg_client: TestClient, owner: dict
) -> None:
    cid, jid = _entities(pg_client, owner)
    hdrs = {**owner["hdrs"], "Idempotency-Key": uuid.uuid4().hex}
    body = {"candidate_id": cid, "job_id": jid}
    codes = _race(
        *[lambda: pg_client.post("/api/v1/matching/score", json=body, headers=hdrs)] * 8
    )
    assert set(codes) <= {200, 409} and 200 in codes, codes
    assert pg_client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 200
    with get_session_factory()() as db:
        stored = db.scalar(
            select(func.count(MatchingResult.id)).where(
                MatchingResult.organization_id == uuid.UUID(owner["organization_id"])
            )
        )
    assert stored == 1


def test_concurrent_uploads_keep_exactly_the_referenced_file(
    pg_client: TestClient, owner: dict, tmp_path: Path
) -> None:
    cid, _ = _entities(pg_client, owner)
    codes = _race(
        *[
            lambda i=i: pg_client.post(
                f"/api/v1/candidates/{cid}/resume",
                files={"file": (f"{i}.txt", b"Python developer")},
                headers=owner["hdrs"],
            )
            for i in range(4)
        ]
    )
    assert 200 in codes and all(c in (200, 409) for c in codes), codes
    files = [p for p in (tmp_path / "uploads").rglob("*") if p.is_file()]
    assert len(files) == 1


def test_nul_bytes_are_a_client_error_not_a_crash(pg_client: TestClient, owner: dict) -> None:
    resp = pg_client.post(
        "/api/v1/candidates", json={"full_name": "a\x00b"}, headers=owner["hdrs"]
    )
    assert resp.status_code == 422


def test_metrics_and_heartbeat_reflect_live_dependencies(
    pg_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_settings = Settings(_env_file=None, redis_url=REDIS_URL)  # type: ignore[call-arg]
    monkeypatch.setattr(maintenance, "get_settings", lambda: worker_settings)
    maintenance.heartbeat()
    text = pg_client.get("/metrics").text
    for line in ("tip_postgres_up 1.0", "tip_redis_up 1.0"):
        assert line in text
    age = next(
        line for line in text.splitlines()
        if line.startswith("tip_celery_worker_heartbeat_age_seconds ")
    )
    assert float(age.split()[1]) < 30
    assert pg_client.get("/ready").json()["redis"] == "ok"


def test_redis_outage_degrades_instead_of_hanging(
    migrated: None, tmp_path: Path, shared_inference_engine: Any
) -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        database_url=PG_URL,
        redis_url="redis://127.0.0.1:1/0",
        celery_broker_url="redis://127.0.0.1:1/1",
        rate_limit_backend="redis",
        jwt_secret_key="integration-secret-key-at-least-32-characters",
        upload_storage_dir=tmp_path,
    )
    with TestClient(create_app(cfg, inference_engine=shared_inference_engine)) as client:
        login = client.post(
            "/api/v1/auth/login", json={"email": "nobody@pg.ai", "password": "wrong-password"}
        )
        metrics = client.get("/metrics").text
    assert login.status_code in (401, 503)
    assert "tip_redis_up 0.0" in metrics
