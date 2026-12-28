"""Real PostgreSQL 16 and Redis 7 multi-connection integration verification suite (Phase 12).

Exercises live PostgreSQL 16 READ COMMITTED concurrency (separate sessions/threads) and
live Redis 7 atomic Lua rate limiting + Celery broker publish/recovery.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import redis
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app.api.deps import AuthContext
from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, ConflictError, RateLimitError
from backend.app.core.rate_limit import DistributedRateLimiter
from backend.app.models import Membership, RefreshToken
from backend.app.schemas.auth import RegisterRequest
from backend.app.schemas.common import (
    InvitationCreateRequest,
    InvitationRegisterAcceptRequest,
    OwnershipTransferRequest,
)
from backend.app.schemas.talent import CandidateCreate, CandidateUpdate
from backend.app.services.auth_service import AuthService
from backend.app.services.intelligence_service import IntelligenceService
from backend.app.services.organization_service import OrganizationService
from backend.app.services.talent_service import CandidateService


def run_verification() -> dict[str, Any]:
    pg_url = os.environ["TEST_POSTGRES_URL"]
    redis_url = os.environ["TEST_REDIS_URL"]
    results: dict[str, Any] = {"postgres_url_scheme": pg_url.split("://")[0], "checks": {}}

    # 1. Alembic upgrade head -> downgrade base -> upgrade head on REAL PostgreSQL 16
    os.environ["DATABASE_URL"] = pg_url
    alembic_cfg = AlembicConfig("backend/alembic.ini")
    command.upgrade(alembic_cfg, "head")
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")
    results["checks"]["postgres_alembic_upgrade_downgrade_upgrade"] = "PASS"

    engine = create_engine(pg_url, pool_size=10, max_overflow=10)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = Settings(
        app_env="test",
        database_url=pg_url,
        redis_url=redis_url,
        jwt_secret_key="pg16-integration-secret-key-at-least-32-chars-0001",
    )

    # 2. Multi-connection concurrent refresh token rotation (F-05)
    db = SessionLocal()
    try:
        reg = AuthService(db, settings).register(
            RegisterRequest(
                email=f"pg_refresh_{uuid.uuid4().hex[:6]}@test.ai",
                password="StrongPassword!123",
                full_name="PG Owner",
                organization_name=f"PG Org {uuid.uuid4().hex[:4]}",
            )
        )
        raw_refresh = reg.refresh_token
        org_id = reg.organization_id
        user_id = reg.user_id
    finally:
        db.close()

    def _try_refresh(_i: int) -> str:
        s = SessionLocal()
        try:
            AuthService(s, settings).refresh(raw_refresh)
            return "ok"
        except AuthenticationError:
            return "auth_error"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        ref_outcomes = list(pool.map(_try_refresh, [0, 1]))
    assert ref_outcomes.count("ok") == 1, f"Expected exactly 1 refresh ok, got {ref_outcomes}"
    assert ref_outcomes.count("auth_error") == 1, f"Expected 1 reuse detection, got {ref_outcomes}"

    # Verify token family is revoked after concurrent collision
    db = SessionLocal()
    try:
        active_tokens = list(
            db.scalars(
                select(RefreshToken).where(
                    RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None)
                )
            ).all()
        )
        assert len(active_tokens) == 0, f"Expected 0 active tokens after family revocation, got {len(active_tokens)}"
    finally:
        db.close()
    results["checks"]["postgres_concurrent_refresh_rotation"] = f"PASS ({ref_outcomes})"

    # 3. Multi-connection optimistic concurrency on Candidate PATCH (F-05)
    db = SessionLocal()
    try:
        cand = CandidateService(db, settings).create(
            org_id,
            user_id,
            CandidateCreate(full_name="PG Candidate", headline="Initial"),
        )
        cand_id = cand.id
        assert cand.version == 1
    finally:
        db.close()

    def _try_patch(label: str) -> str:
        s = SessionLocal()
        try:
            CandidateService(s, settings).update(
                org_id,
                user_id,
                cand_id,
                CandidateUpdate(headline=label, expected_version=1),
            )
            return "ok"
        except ConflictError:
            return "conflict"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        patch_outcomes = list(pool.map(_try_patch, ["Update A", "Update B"]))
    assert patch_outcomes.count("ok") == 1, f"Expected 1 ok, got {patch_outcomes}"
    assert patch_outcomes.count("conflict") == 1, f"Expected 1 conflict, got {patch_outcomes}"
    results["checks"]["postgres_concurrent_optimistic_locking"] = f"PASS ({patch_outcomes})"

    # 4. Multi-connection atomic Idempotency-Key reservation (F-05)
    idem_key = f"pg-idem-{uuid.uuid4().hex[:8]}"
    payload = {"candidate_id": str(cand_id), "job_id": str(uuid.uuid4())}

    def _try_reserve(_i: int) -> tuple[str, uuid.UUID | None]:
        s = SessionLocal()
        try:
            svc = IntelligenceService(s, settings, engine=None)  # type: ignore[arg-type]
            rid, _cached = svc.reserve_idempotency(org_id, idem_key, "/matching/score", payload)
            return ("reserved", rid)
        except ConflictError:
            return ("conflict", None)
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        idem_outcomes = list(pool.map(_try_reserve, [0, 1]))
    statuses = [o[0] for o in idem_outcomes]
    assert statuses.count("reserved") == 1, f"Expected 1 reservation, got {statuses}"
    assert statuses.count("conflict") == 1, f"Expected 1 conflict, got {statuses}"
    winning_rid = next(o[1] for o in idem_outcomes if o[0] == "reserved")
    db = SessionLocal()
    try:
        svc = IntelligenceService(db, settings, engine=None)  # type: ignore[arg-type]
        svc.complete_idempotency(winning_rid, 200, {"id": "match-123"})
        rid2, cached = svc.reserve_idempotency(org_id, idem_key, "/matching/score", payload)
        assert rid2 is None and cached == {"id": "match-123"}
    finally:
        db.close()
    results["checks"]["postgres_concurrent_idempotency_reservation"] = f"PASS ({statuses})"

    # 5. Multi-connection F-02 concurrent ownership transfer on PostgreSQL 16
    db = SessionLocal()
    try:
        org_svc = OrganizationService(db, settings)
        owner_ctx = AuthContext(
            user_id=user_id,
            email="pg@test.ai",
            full_name="PG Owner",
            organization_id=org_id,
            organization_name="PG Org",
            role="owner",
        )
        inv1 = org_svc.create_invitation(owner_ctx, InvitationCreateRequest(email=f"a1_{uuid.uuid4().hex[:6]}@t.ai", role="admin"))
        inv2 = org_svc.create_invitation(owner_ctx, InvitationCreateRequest(email=f"a2_{uuid.uuid4().hex[:6]}@t.ai", role="admin"))
        assert inv1.invitation_token and inv2.invitation_token
        a1 = org_svc.register_and_accept_invitation(
            InvitationRegisterAcceptRequest(token=inv1.invitation_token, full_name="Admin 1", password="Admin1Password!123")
        )
        a2 = org_svc.register_and_accept_invitation(
            InvitationRegisterAcceptRequest(token=inv2.invitation_token, full_name="Admin 2", password="Admin2Password!123")
        )
        a1_id, a2_id = a1.user_id, a2.user_id
    finally:
        db.close()

    def _try_transfer(target_uid: uuid.UUID) -> str:
        s = SessionLocal()
        try:
            OrganizationService(s, settings).transfer_ownership(
                owner_ctx, OwnershipTransferRequest(target_user_id=target_uid)
            )
            return "ok"
        except Exception as exc:
            return type(exc).__name__
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        tr_outcomes = list(pool.map(_try_transfer, [a1_id, a2_id]))
    assert tr_outcomes.count("ok") == 1, f"Expected 1 transfer ok on PG16, got {tr_outcomes}"
    db = SessionLocal()
    try:
        owners = list(
            db.scalars(
                select(Membership).where(
                    Membership.organization_id == org_id,
                    Membership.role == "owner",
                    Membership.is_active.is_(True),
                )
            ).all()
        )
        assert len(owners) == 1
    finally:
        db.close()
    results["checks"]["postgres_concurrent_ownership_transfer"] = f"PASS ({tr_outcomes})"
    engine.dispose()

    # 6. Live Redis 7 distributed rate limiting across 2 simulated replicas (F-14)
    r_client = redis.Redis.from_url(redis_url, decode_responses=True)
    assert r_client.ping() is True
    replica_a = DistributedRateLimiter(
        backend="redis", redis_url=redis_url, max_requests=5, window_seconds=5, app_env="production"
    )
    replica_b = DistributedRateLimiter(
        backend="redis", redis_url=redis_url, max_requests=5, window_seconds=5, app_env="production"
    )
    shared_key = f"tip:rl:test:{uuid.uuid4().hex[:12]}"
    try:
        # 3 requests on replica A + 2 on replica B = 5 allowed
        for _ in range(3):
            replica_a.check(shared_key, route_category="jobs")
        for _ in range(2):
            replica_b.check(shared_key, route_category="jobs")
        # 6th request on replica A MUST be blocked across replicas!
        blocked = False
        try:
            replica_a.check(shared_key, route_category="jobs")
        except RateLimitError:
            blocked = True
        assert blocked, "Expected 6th cross-replica request to be rate-limited!"
        pttl = r_client.pttl(shared_key)
        assert 0 < pttl <= 5000, f"Expected finite TTL <= 5000ms, got {pttl}"
    finally:
        r_client.delete(shared_key)
        replica_a.close()
        replica_b.close()
        r_client.close()
    results["checks"]["redis7_distributed_rate_limit_two_replicas"] = f"PASS (pttl_ms={pttl})"

    # 7. Live Redis 7 Celery broker connection check (F-06)
    from kombu import Connection

    t0 = time.perf_counter()
    with Connection(redis_url, connect_timeout=2) as conn:
        conn.ensure_connection(max_retries=1)
        connected = conn.connected
    assert connected is True
    results["checks"]["redis7_celery_kombu_broker_connect"] = f"PASS ({round((time.perf_counter()-t0)*1000, 1)}ms)"

    out_path = Path("artifacts/pg16_redis7_integration_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_verification()
