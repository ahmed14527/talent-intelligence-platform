"""Comprehensive regression tests for F-02: RBAC Privilege Escalation, Cross-Tenant Co-option,
Account Enumeration Prevention, Invitation Consent Lifecycle, and Ownership Transfer.

Covers all 23 F-02 security requirements across API and service layers.
Note: Concurrency checks below run against SQLite (in-process test DB); true multi-connection
PostgreSQL 16 READ COMMITTED lock verification must additionally run in staging CI.
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select, update

from backend.app.core.config import Settings
from backend.app.database.session import get_session_factory
from backend.app.models import AuditEvent, Membership, Organization, OrganizationInvitation, User
from backend.app.schemas.common import InvitationCreateRequest
from backend.app.services.organization_service import OrganizationService
from backend.tests.conftest import auth_headers, register_tenant


def _invite_and_register(
    client: TestClient, actor_token: str, *, email: str, full_name: str, password: str, role: str
) -> dict:
    inv = client.post(
        "/api/v1/organizations/invitations",
        json={"email": email, "role": role},
        headers=auth_headers(actor_token),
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


def test_f02_role_escalation_protection(client: TestClient) -> None:
    owner = register_tenant(
        client,
        email="owner@alpha.ai",
        password="OwnerPassword!123",
        full_name="Alpha Owner",
        org_name="Alpha Corp",
    )
    admin = _invite_and_register(
        client, owner["access_token"], email="admin@alpha.ai", full_name="Alpha Admin", password="AdminPassword!123", role="admin"
    )
    recruiter = _invite_and_register(
        client, owner["access_token"], email="rec@alpha.ai", full_name="Alpha Recruiter", password="RecruPassword!123", role="recruiter"
    )
    viewer = _invite_and_register(
        client, owner["access_token"], email="viewer@alpha.ai", full_name="Alpha Viewer", password="ViewePassword!123", role="viewer"
    )

    members = client.get("/api/v1/organizations/members", headers=auth_headers(owner["access_token"])).json()
    admin_mem_id = next(m["id"] for m in members if m["email"] == "admin@alpha.ai")
    rec_mem_id = next(m["id"] for m in members if m["email"] == "rec@alpha.ai")
    owner_mem_id = next(m["id"] for m in members if m["email"] == "owner@alpha.ai")

    # 1. Legacy direct member creation endpoint is blocked (403)
    direct = client.post(
        "/api/v1/organizations/members",
        json={
            "email": "someone@alpha.ai",
            "full_name": "Someone",
            "password": "SomePassword!123",
            "role": "recruiter",
        },
        headers=auth_headers(owner["access_token"]),
    )
    assert direct.status_code == 403

    # 1 & 5. Admin CANNOT invite owner, admin, or platform_admin via invitation payloads
    for forbidden_role in ("owner", "OWNER", "admin", "platform_admin", "superadmin"):
        r = client.post(
            "/api/v1/organizations/invitations",
            json={"email": "new@alpha.ai", "role": forbidden_role},
            headers=auth_headers(admin["access_token"]),
        )
        assert r.status_code in (403, 422), f"Admin must not invite {forbidden_role}: got {r.status_code}"

    # Owner ALSO cannot invite owner directly (must use ownership transfer)
    owner_inv_owner = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "secondowner@alpha.ai", "role": "owner"},
        headers=auth_headers(owner["access_token"]),
    )
    assert owner_inv_owner.status_code in (403, 422)

    # 2. Admin cannot self-escalate or modify owner role
    self_esc = client.patch(
        f"/api/v1/organizations/members/{admin_mem_id}/role",
        json={"role": "admin"},
        headers=auth_headers(admin["access_token"]),
    )
    assert self_esc.status_code == 403

    demote_owner = client.patch(
        f"/api/v1/organizations/members/{owner_mem_id}/role",
        json={"role": "viewer"},
        headers=auth_headers(admin["access_token"]),
    )
    assert demote_owner.status_code == 403

    # Admin cannot promote recruiter to admin
    promote_to_admin = client.patch(
        f"/api/v1/organizations/members/{rec_mem_id}/role",
        json={"role": "admin"},
        headers=auth_headers(admin["access_token"]),
    )
    assert promote_to_admin.status_code == 403

    # Admin CAN legitimately invite & update a viewer -> recruiter (within authorized scope)
    ok_update = client.patch(
        f"/api/v1/organizations/members/{rec_mem_id}/role",
        json={"role": "ml_engineer"},
        headers=auth_headers(admin["access_token"]),
    )
    assert ok_update.status_code == 200
    assert ok_update.json()["role"] == "ml_engineer"

    # 3 & 4. Viewer and Recruiter cannot invite or update roles
    for low_tok in (viewer["access_token"], recruiter["access_token"]):
        assert (
            client.post(
                "/api/v1/organizations/invitations",
                json={"email": "x@alpha.ai", "role": "viewer"},
                headers=auth_headers(low_tok),
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/organizations/members/{rec_mem_id}/role",
                json={"role": "admin"},
                headers=auth_headers(low_tok),
            ).status_code
            == 403
        )

    # 6. Tenant role cannot grant platform privileges via extra payload fields
    plat_attempt = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "p@alpha.ai", "role": "admin", "is_platform_admin": True},
        headers=auth_headers(owner["access_token"]),
    )
    assert plat_attempt.status_code == 422

    # Verify failed operations did not mutate owner/admin roles
    after_members = client.get("/api/v1/organizations/members", headers=auth_headers(owner["access_token"])).json()
    roles_by_email = {m["email"]: m["role"] for m in after_members}
    assert roles_by_email["owner@alpha.ai"] == "owner"
    assert roles_by_email["admin@alpha.ai"] == "admin"

    # Admin cannot revoke a pending admin-role invitation created by the owner
    owner_admin_inv = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "future-admin@alpha.ai", "role": "admin"},
        headers=auth_headers(owner["access_token"]),
    )
    assert owner_admin_inv.status_code == 201
    admin_revoke_attempt = client.delete(
        f"/api/v1/organizations/invitations/{owner_admin_inv.json()['id']}",
        headers=auth_headers(admin["access_token"]),
    )
    assert admin_revoke_attempt.status_code == 403


def test_f02_cross_tenant_cooption_enumeration_and_invitation_lifecycle(client: TestClient) -> None:
    org_a = register_tenant(
        client,
        email="owner@orga.ai",
        password="OrgAPassword!123",
        full_name="Owner Alpha",
        org_name="Org Alpha",
    )
    org_b = register_tenant(
        client,
        email="bob@orgb.ai",
        password="OrgBPassword!123",
        full_name="Secret Name Bob",
        org_name="Org Beta",
    )
    org_c = register_tenant(
        client,
        email="charlie@orgc.ai",
        password="OrgCPassword!123",
        full_name="Charlie Third",
        org_name="Org Gamma",
    )

    # 7 & 8. Privacy-preserving invitation creation: identical response structure & status
    # whether email exists in Org B ("bob@orgb.ai") or does NOT exist ("nobody@unknown.ai")!
    inv_existing = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "bob@orgb.ai", "role": "recruiter"},
        headers=auth_headers(org_a["access_token"]),
    )
    inv_nonexistent = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "nobody@unknown.ai", "role": "recruiter"},
        headers=auth_headers(org_a["access_token"]),
    )
    assert inv_existing.status_code == 201
    assert inv_nonexistent.status_code == 201
    assert inv_existing.json()["message"] == inv_nonexistent.json()["message"]
    assert "Secret Name Bob" not in inv_existing.text
    assert set(inv_existing.json().keys()) == set(inv_nonexistent.json().keys())

    # Bob is NOT attached to Org A prior to explicit consent!
    members_a = client.get("/api/v1/organizations/members", headers=auth_headers(org_a["access_token"])).json()
    assert all(m["email"] != "bob@orgb.ai" for m in members_a)

    bob_token = inv_existing.json()["invitation_token"]

    # 10. Unrelated authenticated account (Charlie) CANNOT accept Bob's invitation
    wrong_acct = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": bob_token},
        headers=auth_headers(org_c["access_token"]),
    )
    assert wrong_acct.status_code == 403

    # 11. Tampered token fails safely; organization_id in payload rejected (extra=forbid)
    tampered = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": bob_token[:-2] + "XX"},
        headers=auth_headers(org_b["access_token"]),
    )
    assert tampered.status_code == 422

    redirect_org = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": bob_token, "organization_id": org_c["organization_id"]},
        headers=auth_headers(org_b["access_token"]),
    )
    assert redirect_org.status_code == 422

    # 15. Bob explicitly consents & accepts his invitation -> exactly one membership in Org A
    accepted = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": bob_token},
        headers=auth_headers(org_b["access_token"]),
    )
    assert accepted.status_code == 200, accepted.text
    bob_mem_in_a = accepted.json()
    assert bob_mem_in_a["role"] == "recruiter"

    # Organization switching grants ONLY the invited role (recruiter), never Org B's owner role
    db = get_session_factory()()
    try:
        org_a_row = db.get(Organization, uuid.UUID(org_a["organization_id"]))
        assert org_a_row is not None
        org_a_slug = org_a_row.slug
    finally:
        db.close()

    bob_in_a_login = client.post(
        "/api/v1/auth/login",
        json={
            "email": "bob@orgb.ai",
            "password": "OrgBPassword!123",
            "organization_slug": org_a_slug,
        },
    )
    assert bob_in_a_login.status_code == 200
    assert bob_in_a_login.json()["role"] == "recruiter"
    # Bob as recruiter in Org A cannot invite members or transfer Org A ownership
    assert (
        client.post(
            "/api/v1/organizations/invitations",
            json={"email": "escalate@orga.ai", "role": "viewer"},
            headers=auth_headers(bob_in_a_login.json()["access_token"]),
        ).status_code
        == 403
    )

    # Production environment omits raw invitation_token from creator response (anti-enumeration)
    from backend.app.api.deps import AuthContext

    db = get_session_factory()()
    try:
        prod_settings = Settings(
            app_env="production",
            debug=False,
            database_url="sqlite:///:memory:",  # independent of any developer .env
            jwt_secret_key="prod-unique-random-secret-key-at-least-32-chars-99999",
        )
        prod_ctx = AuthContext(
            user_id=uuid.UUID(org_a["user_id"]),
            email="owner@orga.ai",
            full_name="Owner Alpha",
            organization_id=uuid.UUID(org_a["organization_id"]),
            organization_name="Org Alpha",
            role="owner",
        )
        prod_inv = OrganizationService(db, prod_settings).create_invitation(
            prod_ctx, InvitationCreateRequest(email="secret@other.ai", role="viewer")
        )
        assert prod_inv.invitation_token is None
    finally:
        db.close()

    # 14. Reusing already-accepted invitation token is rejected
    replay = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": bob_token},
        headers=auth_headers(org_b["access_token"]),
    )
    assert replay.status_code == 422

    # 17. Removing Bob from Org A does NOT affect Bob's ownership membership in Org B!
    rm = client.delete(
        f"/api/v1/organizations/members/{bob_mem_in_a['id']}",
        headers=auth_headers(org_a["access_token"]),
    )
    assert rm.status_code == 200

    bob_me_in_b = client.get("/api/v1/auth/me", headers=auth_headers(org_b["access_token"]))
    assert bob_me_in_b.status_code == 200
    assert bob_me_in_b.json()["role"] == "owner"

    # Cross-tenant membership modification (Org A targeting Org B's membership ID) returns 404
    members_b = client.get("/api/v1/organizations/members", headers=auth_headers(org_b["access_token"])).json()
    bob_mem_in_b_id = members_b[0]["id"]
    assert (
        client.patch(
            f"/api/v1/organizations/members/{bob_mem_in_b_id}/role",
            json={"role": "viewer"},
            headers=auth_headers(org_a["access_token"]),
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/v1/organizations/members/{bob_mem_in_b_id}",
            headers=auth_headers(org_a["access_token"]),
        ).status_code
        == 404
    )

    # 13. Revoked invitation cannot be accepted
    inv_rev = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "bob@orgb.ai", "role": "viewer"},
        headers=auth_headers(org_a["access_token"]),
    ).json()
    rev_res = client.delete(
        f"/api/v1/organizations/invitations/{inv_rev['id']}",
        headers=auth_headers(org_a["access_token"]),
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["status"] == "revoked"
    assert (
        client.post(
            "/api/v1/organizations/invitations/accept",
            json={"token": inv_rev["invitation_token"]},
            headers=auth_headers(org_b["access_token"]),
        ).status_code
        == 422
    )

    # 12. Expired invitation is rejected
    inv_exp = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "bob@orgb.ai", "role": "viewer"},
        headers=auth_headers(org_a["access_token"]),
    ).json()
    db = get_session_factory()()
    try:
        db.execute(
            update(OrganizationInvitation)
            .where(OrganizationInvitation.id == uuid.UUID(inv_exp["id"]))
            .values(expires_at=datetime.now(UTC) - timedelta(hours=1))
        )
        db.commit()
    finally:
        db.close()

    exp_accept = client.post(
        "/api/v1/organizations/invitations/accept",
        json={"token": inv_exp["invitation_token"]},
        headers=auth_headers(org_b["access_token"]),
    )
    assert exp_accept.status_code == 422
    assert "expired" in exp_accept.text.lower()


def test_f02_owner_lifecycle_transfer_concurrency_and_audit(client: TestClient) -> None:
    # 18. Initial owner creation works via register
    owner = register_tenant(
        client,
        email="founder@owned.ai",
        password="FounderPassword!123",
        full_name="Founder",
        org_name="Owned Corp",
    )
    assert owner["role"] == "owner"

    admin1 = _invite_and_register(
        client, owner["access_token"], email="admin1@owned.ai", full_name="Admin 1", password="Admin1Password!123", role="admin"
    )
    admin2 = _invite_and_register(
        client, owner["access_token"], email="admin2@owned.ai", full_name="Admin 2", password="Admin2Password!123", role="admin"
    )

    outsider = register_tenant(
        client,
        email="outsider@other.ai",
        password="OutsiderPassword!123",
        full_name="Outsider",
        org_name="Other Corp",
    )

    # 19. Non-owner (admin1) CANNOT transfer ownership
    unauth_transfer = client.post(
        "/api/v1/organizations/ownership/transfer",
        json={"target_user_id": admin2["user_id"]},
        headers=auth_headers(admin1["access_token"]),
    )
    assert unauth_transfer.status_code == 403

    # Owner cannot transfer ownership to a user outside the organization
    cross_transfer = client.post(
        "/api/v1/organizations/ownership/transfer",
        json={"target_user_id": outsider["user_id"]},
        headers=auth_headers(owner["access_token"]),
    )
    assert cross_transfer.status_code == 404

    # Owner cannot be deleted directly (prevents ownerless organization)
    members = client.get("/api/v1/organizations/members", headers=auth_headers(owner["access_token"])).json()
    owner_mem_id = next(m["id"] for m in members if m["email"] == "founder@owned.ai")
    assert (
        client.delete(
            f"/api/v1/organizations/members/{owner_mem_id}",
            headers=auth_headers(admin1["access_token"]),
        ).status_code
        == 403
    )

    # 20 & 21. Concurrent ownership transfer race (SQLite in-process test):
    # Two simultaneous transfers from Founder -> Admin1 and Founder -> Admin2
    # Must result in AT MOST ONE succeeded transfer, exactly 1 active owner, and never ownerless!
    def _try_transfer(target_uid: str) -> int:
        r = client.post(
            "/api/v1/organizations/ownership/transfer",
            json={"target_user_id": target_uid, "previous_owner_new_role": "admin"},
            headers=auth_headers(owner["access_token"]),
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(_try_transfer, [admin1["user_id"], admin2["user_id"]]))

    assert statuses.count(200) == 1, f"Expected exactly 1 successful transfer, got {statuses}"
    assert any(code in (403, 409) for code in statuses)

    # Verify DB ownership invariant: exactly 1 active owner in Owned Corp
    db = get_session_factory()()
    try:
        owners = list(
            db.scalars(
                select(Membership).where(
                    Membership.organization_id == uuid.UUID(owner["organization_id"]),
                    Membership.role == "owner",
                    Membership.is_active.is_(True),
                )
            ).all()
        )
        assert len(owners) == 1
        assert owners[0].user_id in (uuid.UUID(admin1["user_id"]), uuid.UUID(admin2["user_id"]))

        # 22 & 23. Verify audit events recorded for transfer, denial, and invitation lifecycle
        actions = set(
            db.scalars(
                select(AuditEvent.action).where(
                    AuditEvent.organization_id == uuid.UUID(owner["organization_id"])
                )
            ).all()
        )
        assert "organization.ownership_transferred" in actions
        assert "organization.ownership_transfer_denied" in actions
        assert "organization.invitation_created" in actions
        assert "organization.invitation_registered_accepted" in actions

        # Verify no user accidentally gained platform admin during membership operations
        plat_admins = list(db.scalars(select(User).where(User.is_platform_admin.is_(True))).all())
        assert plat_admins == []
    finally:
        db.close()
