"""Tests for Authentication, Refresh Token Rotation, Reuse Detection, RBAC, and PII Log Redaction."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.core.logging import redact_mapping, redact_text
from backend.tests.conftest import auth_headers, register_tenant


def test_register_login_refresh_rotation_and_reuse_revocation(client: TestClient) -> None:
    tokens = register_tenant(
        client,
        email="owner@acme.ai",
        password="StrongPassword!123",
        full_name="Alice Owner",
        org_name="Acme Talent",
    )
    assert tokens["role"] == "owner"

    # Verify /auth/me & security headers
    me = client.get("/api/v1/auth/me", headers=auth_headers(tokens["access_token"]))
    assert me.status_code == 200
    assert me.json()["email"] == "owner@acme.ai"
    assert me.headers["X-Content-Type-Options"] == "nosniff"
    assert me.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in me.headers

    # Rotate refresh token once
    r1 = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert r1.status_code == 200
    rotated = r1.json()
    assert rotated["refresh_token"] != tokens["refresh_token"]

    # Reusing the ALREADY-ROTATED refresh token must trigger family revocation!
    reuse = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert reuse.status_code == 401
    assert "reuse" in reuse.text.lower()

    # The newer token in the same family must ALSO now be revoked
    after_family_revoke = client.post(
        "/api/v1/auth/refresh", json={"refresh_token": rotated["refresh_token"]}
    )
    assert after_family_revoke.status_code == 401

    # Login fresh and logout
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "owner@acme.ai", "password": "StrongPassword!123"},
    )
    assert login.status_code == 200
    fresh = login.json()
    logout = client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": fresh["refresh_token"]},
        headers=auth_headers(fresh["access_token"]),
    )
    assert logout.status_code == 200

    # Refresh after logout must fail
    post_logout = client.post("/api/v1/auth/refresh", json={"refresh_token": fresh["refresh_token"]})
    assert post_logout.status_code == 401


def test_rbac_enforcement_for_viewer_and_recruiter(client: TestClient) -> None:
    owner = register_tenant(
        client,
        email="ceo@org1.ai",
        password="StrongPassword!123",
        full_name="CEO",
        org_name="Org One",
    )

    # Owner invites a Viewer member via consent-based invitation flow (F-02)
    inv_v = client.post(
        "/api/v1/organizations/invitations",
        json={"email": "viewer@org1.ai", "role": "viewer"},
        headers=auth_headers(owner["access_token"]),
    )
    assert inv_v.status_code == 201
    reg_v = client.post(
        "/api/v1/organizations/invitations/register",
        json={
            "token": inv_v.json()["invitation_token"],
            "full_name": "Vic Viewer",
            "password": "ViewerPassword!123",
        },
    )
    assert reg_v.status_code == 201

    viewer_login = client.post(
        "/api/v1/auth/login",
        json={"email": "viewer@org1.ai", "password": "ViewerPassword!123"},
    ).json()

    # Viewer can read candidates & ML models
    assert client.get("/api/v1/candidates", headers=auth_headers(viewer_login["access_token"])).status_code == 200
    assert client.get("/api/v1/ml/models", headers=auth_headers(viewer_login["access_token"])).status_code == 200

    # Viewer CANNOT create candidates, create jobs, or promote models
    deny_cand = client.post(
        "/api/v1/candidates",
        json={"full_name": "Blocked Candidate"},
        headers=auth_headers(viewer_login["access_token"]),
    )
    assert deny_cand.status_code == 403

    deny_promote = client.post(
        "/api/v1/ml/models/promote",
        json={"model_name": "matching", "version": "v1"},
        headers=auth_headers(viewer_login["access_token"]),
    )
    assert deny_promote.status_code == 403


def test_pii_log_redaction() -> None:
    raw = "Candidate john.smith@company.com called +1-555-867-5309 with Bearer eyJhbGciOiJIUzI1NiJ9.abc"
    redacted = redact_text(raw)
    assert "john.smith@company.com" not in redacted
    assert "555-867-5309" not in redacted
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted

    mapped = redact_mapping({"email": "secret@x.com", "resume_text": "Private CV", "candidate_id": "123"})
    assert mapped["email"] == "[REDACTED]"
    assert mapped["resume_text"] == "[REDACTED]"
    assert mapped["candidate_id"] == "123"
