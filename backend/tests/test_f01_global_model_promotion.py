"""Comprehensive regression tests for F-01: Cross-Tenant Global Model Promotion.

Verifies all 12 required F-01 security controls across both API and service boundaries:
1. Anonymous users denied.
2. Ordinary viewer members denied.
3. Recruiters denied.
4. Tenant admins denied.
5. Tenant owners without platform privilege denied.
6. Users possessing tenant ML_MANAGE (ml_engineer) denied.
7. Explicitly authorized platform administrators succeed.
8. Tenant admins cannot alter global model metadata through alternate endpoints/services.
9. Unauthorized requests cause zero registry mutations.
10. Authorization failures and successes are recorded in audit events without internal paths.
11. Payload manipulation cannot manufacture platform privileges.
12. Cross-tenant promotion attempts remain rejected regardless of active organization.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.api.deps import AuthContext
from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthorizationError
from backend.app.core.security import PlatformPermission
from backend.app.database.base import Base
from backend.app.database.session import get_session_factory, init_db_engine
from backend.app.main import create_app
from backend.app.models import AuditEvent, User
from backend.app.services.mlops_service import MLOpsService
from backend.tests.conftest import auth_headers, register_tenant
from ml.inference.engine import InferenceEngine
from ml.registry.evidence import REQUIRED_EVIDENCE, build_evidence
from ml.registry.store import ModelRegistry
from scripts.bootstrap_platform_admin import set_platform_admin


@pytest.fixture()
def isolated_f01_env(tmp_path: Path, trained_registry_dir: Path):
    """Provide an isolated DB + isolated ModelRegistry copy with v1 (production) and v2 (staging)."""
    reg_copy = tmp_path / "models_store"
    shutil.copytree(trained_registry_dir, reg_copy)
    registry = ModelRegistry(reg_copy)

    # Register a validated non-synthetic staging v2 matching model so F-01 authorization
    # and F-03 production governance transitions can both be verified cleanly.
    v1_rec = registry.get_version("matching", "v1")
    assert v1_rec is not None
    staging_src = tmp_path / "staging_v2_src"
    shutil.copytree(Path(v1_rec.artifact_dir), staging_src)
    checksum = v1_rec.artifact_checksum_sha256
    (staging_src / "evidence").mkdir()
    for kind in REQUIRED_EVIDENCE:
        (staging_src / "evidence" / f"{kind}.json").write_text(
            json.dumps(
                {"artifact_checksum_sha256": checksum, "dataset_version": "real-eval-2026-01"}
            ),
            encoding="utf-8",
        )
    registry.register_model(
        model_name="matching",
        version="v2",
        source_artifact_dir=staging_src,
        checkpoint_filename=v1_rec.checkpoint_file,
        dataset_version="real-eval-2026-01",
        data_origin="consented_real_world",
        git_revision=v1_rec.git_revision,
        seed=v1_rec.seed,
        config=v1_rec.config,
        metrics=v1_rec.metrics,
        stage="staging",
        split_strategy="candidate_disjoint",
        split_manifest_sha256="a" * 64,
        tokenizer_checksum_sha256=v1_rec.tokenizer_checksum_sha256,
        leakage_checks_passed=True,
        governance={
            "real_data_verified": True,
            "leakage_verified": True,
            "evaluation_verified": True,
            "feature_contract_compatible": True,
            "fairness_reviewed": True,
            "documentation_complete": True,
            "evidence": build_evidence(
                staging_src, {k: f"evidence/{k}.json" for k in REQUIRED_EVIDENCE}
            ),
        },
    )

    db_file = tmp_path / "f01_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        jwt_secret_key="f01-test-secret-key-at-least-32-characters-long-001",
        model_registry_dir=reg_copy,
        upload_storage_dir=tmp_path / "uploads",
        celery_task_always_eager=True,
        rate_limit_requests_per_minute=1000,
    )
    db_engine = init_db_engine(db_url)
    Base.metadata.create_all(bind=db_engine)
    inf_engine = InferenceEngine(registry_dir=reg_copy, device="cpu", max_batch_size=8)
    inf_engine.load_all_available()
    app = create_app(settings=settings, inference_engine=inf_engine)

    with TestClient(app) as client:
        yield client, registry, inf_engine, db_url

    inf_engine.shutdown()
    db_engine.dispose()


def _invite_and_register(
    client: TestClient, owner_token: str, *, email: str, full_name: str, password: str, role: str
) -> dict:
    inv = client.post(
        "/api/v1/organizations/invitations",
        json={"email": email, "role": role},
        headers=auth_headers(owner_token),
    )
    assert inv.status_code == 201, inv.text
    reg = client.post(
        "/api/v1/organizations/invitations/register",
        json={
            "token": inv.json()["invitation_token"],
            "full_name": full_name,
            "password": password,
        },
    )
    assert reg.status_code == 201, reg.text
    return reg.json()


def test_f01_role_matrix_and_zero_registry_mutation(isolated_f01_env) -> None:
    client, registry, inf_engine, db_url = isolated_f01_env

    # Org A actors
    owner_a = register_tenant(
        client,
        email="owner@orga.ai",
        password="OwnerPassword!123",
        full_name="Owner A",
        org_name="Org A",
    )
    admin_a = _invite_and_register(
        client, owner_a["access_token"], email="admin@orga.ai", full_name="Admin A", password="AdminPassword!123", role="admin"
    )
    ml_eng_a = _invite_and_register(
        client, owner_a["access_token"], email="ml@orga.ai", full_name="ML Eng A", password="MlEngPassword!123", role="ml_engineer"
    )
    recruiter_a = _invite_and_register(
        client, owner_a["access_token"], email="rec@orga.ai", full_name="Recruiter A", password="RecruPassword!123", role="recruiter"
    )
    viewer_a = _invite_and_register(
        client, owner_a["access_token"], email="view@orga.ai", full_name="Viewer A", password="ViewePassword!123", role="viewer"
    )

    # Org B owner (cross-tenant actor)
    owner_b = register_tenant(
        client,
        email="owner@orgb.ai",
        password="OwnerBPassword!123",
        full_name="Owner B",
        org_name="Org B",
    )

    index_before = registry.index_path.read_text(encoding="utf-8")

    # 1. Anonymous user denied (401)
    anon = client.post("/api/v1/ml/models/promote", json={"model_name": "matching", "version": "v2"})
    assert anon.status_code == 401

    # 2-6 & 12. Every non-platform actor (viewer, recruiter, ml_engineer with ML_MANAGE, admin, owner A, owner B) denied (403)
    for actor_name, tok in [
        ("viewer", viewer_a["access_token"]),
        ("recruiter", recruiter_a["access_token"]),
        ("ml_engineer_with_ML_MANAGE", ml_eng_a["access_token"]),
        ("tenant_admin", admin_a["access_token"]),
        ("tenant_owner_A", owner_a["access_token"]),
        ("tenant_owner_B", owner_b["access_token"]),
    ]:
        me = client.get("/api/v1/auth/me", headers=auth_headers(tok)).json()
        assert me["is_platform_admin"] is False
        assert me["platform_permissions"] == []
        resp = client.post(
            "/api/v1/ml/models/promote",
            json={"model_name": "matching", "version": "v2"},
            headers=auth_headers(tok),
        )
        assert resp.status_code == 403, f"Expected 403 for {actor_name}, got {resp.status_code}"

    # 11. Request payload manipulation cannot manufacture platform privileges
    tampered_promote = client.post(
        "/api/v1/ml/models/promote",
        json={
            "model_name": "matching",
            "version": "v2",
            "is_platform_admin": True,
            "platform_permissions": ["platform:model:promote"],
        },
        headers=auth_headers(owner_a["access_token"]),
    )
    assert tampered_promote.status_code in (403, 422)

    tampered_register = client.post(
        "/api/v1/auth/register",
        json={
            "email": "attacker@evil.ai",
            "password": "EvilPassword!123",
            "full_name": "Evil",
            "organization_name": "Evil Org",
            "is_platform_admin": True,
        },
    )
    assert tampered_register.status_code == 422

    # 9. Verify ZERO registry mutation occurred after all unauthorized attempts
    assert registry.index_path.read_text(encoding="utf-8") == index_before
    assert registry.get_version("matching", "v1").stage == "experimental"  # type: ignore[union-attr]
    assert registry.get_version("matching", "v2").stage == "staging"  # type: ignore[union-attr]

    # 10. Verify denial audit events were recorded
    db = get_session_factory()()
    try:
        denied_events = list(
            db.scalars(select(AuditEvent).where(AuditEvent.action == "platform.permission_denied")).all()
        )
        assert len(denied_events) >= 6
    finally:
        db.close()

    # 8. Service-level bypass attempt (even with forged AuthContext claiming is_platform_admin=True!)
    db = get_session_factory()()
    try:
        forged_ctx = AuthContext(
            user_id=uuid.UUID(owner_a["user_id"]),
            email="owner@orga.ai",
            full_name="Owner A",
            organization_id=uuid.UUID(owner_a["organization_id"]),
            organization_name="Org A",
            role="owner",
            is_platform_admin=True,  # Forged in memory — DB says False!
            platform_permissions=frozenset({PlatformPermission.PLATFORM_MODEL_PROMOTE}),
        )
        with pytest.raises(AuthorizationError):
            MLOpsService(db, inf_engine).promote_model(
                forged_ctx, model_name="matching", version="v2"
            )
        assert registry.index_path.read_text(encoding="utf-8") == index_before
        svc_denied = db.scalar(
            select(AuditEvent).where(AuditEvent.action == "ml.model_promote_denied")
        )
        assert svc_denied is not None
    finally:
        db.close()

    # 7. Bootstrap legitimate platform admin via secure CLI function & verify promotion succeeds
    boot = set_platform_admin(
        email="owner@orga.ai",
        grant=True,
        reason="Audit regression test bootstrap",
        database_url=db_url,
    )
    assert boot["is_platform_admin"] is True

    me_after = client.get("/api/v1/auth/me", headers=auth_headers(owner_a["access_token"])).json()
    assert me_after["is_platform_admin"] is True
    assert "platform:model:promote" in me_after["platform_permissions"]

    # Even an authorized platform admin CANNOT promote synthetic-only v1 to production (F-03 gate)
    blocked_synthetic = client.post(
        "/api/v1/ml/models/promote",
        json={"model_name": "matching", "version": "v1"},
        headers=auth_headers(owner_a["access_token"]),
    )
    assert blocked_synthetic.status_code == 422
    assert registry.get_version("matching", "v1").stage == "experimental"  # type: ignore[union-attr]

    # Authorized platform admin CAN promote fully validated non-synthetic v2
    promoted = client.post(
        "/api/v1/ml/models/promote",
        json={"model_name": "matching", "version": "v2"},
        headers=auth_headers(owner_a["access_token"]),
    )
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["stage"] == "production"
    assert registry.get_version("matching", "v2").stage == "production"  # type: ignore[union-attr]
    assert registry.get_version("matching", "v1").stage == "experimental"  # type: ignore[union-attr]

    # Verify promotion audit event contains required context and NO internal filesystem paths
    db = get_session_factory()()
    try:
        promo_evt = db.scalar(select(AuditEvent).where(AuditEvent.action == "ml.model_promoted"))
        assert promo_evt is not None
        meta = promo_evt.metadata_json
        assert meta["model_name"] == "matching"
        assert meta["previous_version"] is None
        assert meta["requested_version"] == "v2"
        assert meta["result"] == "promoted"
        assert meta["platform_authorization_context"] == "platform_admin"
        assert "artifact_dir" not in meta
        assert "models_store" not in str(meta)

        grant_evt = db.scalar(select(AuditEvent).where(AuditEvent.action == "platform.admin_granted"))
        assert grant_evt is not None
    finally:
        db.close()

    # Revoke platform admin privilege -> immediate denial even with existing valid JWT!
    rev = set_platform_admin(
        email="owner@orga.ai",
        grant=False,
        reason="Revocation test",
        database_url=db_url,
    )
    assert rev["is_platform_admin"] is False
    after_revoke = client.post(
        "/api/v1/ml/models/promote",
        json={"model_name": "matching", "version": "v1"},
        headers=auth_headers(owner_a["access_token"]),
    )
    assert after_revoke.status_code == 403
    assert registry.get_version("matching", "v2").stage == "production"  # type: ignore[union-attr]

    # Verify DB user flag was not mutated by any tenant call
    db = get_session_factory()()
    try:
        u = db.scalar(select(User).where(User.email == "owner@orgb.ai"))
        assert u is not None and u.is_platform_admin is False
    finally:
        db.close()
