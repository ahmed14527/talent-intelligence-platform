"""Regression tests: rate-limit bypass, session revocation, error envelope, config validation."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.rate_limit import (
    build_account_rate_key,
    extract_route_category,
    parse_trusted_networks,
    resolve_client_ip,
)
from backend.app.main import create_app
from backend.tests.conftest import auth_headers, register_tenant

STRONG_JWT = "k7Qw-strong-random-jwt-signing-value-0123456789abcdef"
STRONG_SVC = "z9Xy-strong-random-service-signing-value-0123456789ab"


class _StubEngine:
    device = "cpu"

    def health(self) -> dict[str, Any]:
        return {"ready": True, "device": "cpu", "load_errors": {"matching": "/srv/secret/path"}}

    def shutdown(self) -> None:
        return None


def _app(tmp_path: Path, **overrides: Any) -> TestClient:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'h.db').as_posix()}",
        jwt_secret_key=STRONG_JWT,
        **overrides,
    )
    return TestClient(create_app(cfg, inference_engine=_StubEngine()), raise_server_exceptions=False)


def _register(client: TestClient, email: str = "owner@hard.ai") -> dict:
    return register_tenant(
        client, email=email, password="Password!12345", full_name="Owner", org_name="Hard Org"
    )


# --- rate limiting ---------------------------------------------------------------------------


def test_forged_bearer_tokens_do_not_reset_the_login_rate_limit(tmp_path: Path) -> None:
    with _app(tmp_path, rate_limit_auth_per_minute=5) as client:
        codes = [
            client.post(
                "/api/v1/auth/login",
                json={"email": f"user{i}@x.ai", "password": "wrong-password"},
                headers={"Authorization": f"Bearer forged-{i}"},
            ).status_code
            for i in range(8)
        ]
    assert codes == [401] * 5 + [429] * 3


def test_login_is_throttled_per_account_across_ip_addresses(tmp_path: Path) -> None:
    with _app(
        tmp_path,
        rate_limit_login_per_account=3,
        trusted_proxies="0.0.0.0/0",
        rate_limit_auth_per_minute=100,
    ) as client:
        _register(client)
        codes = [
            client.post(
                "/api/v1/auth/login",
                json={"email": "OWNER@hard.ai", "password": "wrong-password"},
            ).status_code
            for _ in range(4)
        ]
        other = client.post(
            "/api/v1/auth/login", json={"email": "someone@else.ai", "password": "wrong-password"}
        )
    assert codes == [401, 401, 401, 429]
    assert other.status_code == 401
    assert "owner" not in build_account_rate_key("owner@hard.ai")


def test_invitation_token_endpoints_use_the_strict_auth_limit() -> None:
    assert extract_route_category("/api/v1/organizations/invitations/register") == "auth"
    assert extract_route_category("/api/v1/organizations/invitations/accept") == "auth"
    assert extract_route_category("/api/v1/organizations/invitations") == "organizations"


def test_internal_or_malformed_forwarded_hops_cannot_choose_the_client_ip() -> None:
    from backend.tests.test_hardening_f05_f06_f10_f11_f14 import _fake_request

    trusted = parse_trusted_networks(["10.0.0.0/8"])
    spoofed = _fake_request("10.0.0.5", {"X-Forwarded-For": "10.66.66.66, 10.0.0.9"})
    assert resolve_client_ip(spoofed, trusted) == "10.0.0.9"
    garbage = _fake_request("10.0.0.5", {"X-Forwarded-For": "not-an-ip"})
    assert resolve_client_ip(garbage, trusted) == "10.0.0.5"


# --- sessions --------------------------------------------------------------------------------


def test_logout_with_an_already_rotated_token_revokes_the_live_session(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        first = _register(client)
        rotated = client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        ).json()
        out = client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": first["refresh_token"]},
            headers=auth_headers(first["access_token"]),
        )
        assert out.status_code == 200
        again = client.post(
            "/api/v1/auth/refresh", json={"refresh_token": rotated["refresh_token"]}
        )
    assert again.status_code == 401


def test_removed_member_cannot_resume_a_session_after_being_added_again(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        owner = _register(client)
        hdrs = auth_headers(owner["access_token"])

        def invite() -> str:
            resp = client.post(
                "/api/v1/organizations/invitations",
                json={"email": "bob@x.ai", "role": "viewer"},
                headers=hdrs,
            )
            return str(resp.json()["invitation_token"])

        bob = client.post(
            "/api/v1/organizations/invitations/register",
            json={"token": invite(), "full_name": "Bob", "password": "Password!12345"},
        ).json()
        members = client.get("/api/v1/organizations/members", headers=hdrs).json()
        bob_membership = next(m["id"] for m in members if m["email"] == "bob@x.ai")
        assert (
            client.delete(
                f"/api/v1/organizations/members/{bob_membership}", headers=hdrs
            ).status_code
            == 200
        )
        resumed = client.post("/api/v1/auth/refresh", json={"refresh_token": bob["refresh_token"]})
    assert resumed.status_code == 401


def test_unknown_account_login_still_runs_a_password_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.services import auth_service

    calls: list[str] = []
    monkeypatch.setattr(auth_service, "verify_dummy_password", lambda p: calls.append(p))
    with _app(tmp_path) as client:
        resp = client.post(
            "/api/v1/auth/login", json={"email": "ghost@x.ai", "password": "some-password"}
        )
    assert resp.status_code == 401
    assert calls == ["some-password"]


# --- request handling ------------------------------------------------------------------------


def test_unhandled_errors_keep_headers_envelope_and_are_counted(tmp_path: Path) -> None:
    client = _app(tmp_path)

    @client.app.get("/boom")  # type: ignore[attr-defined]
    def boom() -> None:
        raise ValueError("internal detail /srv/app/secret")

    with client:
        resp = client.get("/boom")
        metrics = client.get("/metrics").text
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "internal_error"
    assert "secret" not in resp.text
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert 'path="/boom",status_code="500"' in metrics


def test_unmatched_paths_share_one_metric_series(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        for i in range(3):
            assert client.get(f"/scan-{i}").status_code == 404
        metrics = client.get("/metrics").text
    assert "__unmatched__" in metrics
    assert "/scan-1" not in metrics


def test_validation_errors_never_echo_submitted_secrets(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        resp = client.post(
            "/api/v1/auth/register",
            json={
                "email": "a@b.ai",
                "password": "hunter2",
                "full_name": "A B",
                "organization_name": "Org",
            },
        )
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "password"]
    assert "hunter2" not in resp.text


def test_request_id_is_validated_before_being_reflected_or_logged(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        good = client.get("/health", headers={"X-Request-ID": "trace-123"})
        bad = client.get("/health", headers={"X-Request-ID": "x" * 500})
    assert good.headers["X-Request-ID"] == "trace-123"
    assert len(bad.headers["X-Request-ID"]) == 36


def test_oversized_bodies_are_rejected_with_and_without_content_length(tmp_path: Path) -> None:
    with _app(tmp_path, max_json_body_bytes=2048) as client:
        declared = client.post(
            "/api/v1/auth/login", content=b"{" + b" " * 4096, headers={"Content-Type": "application/json"}
        )

        def stream():
            for _ in range(10):
                yield b" " * 1024

        chunked = client.post(
            "/api/v1/auth/login", content=stream(), headers={"Content-Type": "application/json"}
        )
    assert declared.status_code == 413
    assert chunked.status_code == 413


def test_readiness_does_not_leak_load_errors(tmp_path: Path) -> None:
    with _app(tmp_path) as client:
        body = client.get("/ready")
    assert body.status_code == 200
    assert body.json()["redis"] == "not_configured"
    assert "secret" not in body.text


# --- configuration ---------------------------------------------------------------------------


@pytest.mark.parametrize("env", ["staging", "production"])
@pytest.mark.parametrize(
    ("override", "message"),
    [
        (
            {"jwt_secret_key": "dev-compose-secret-key-replace-before-production-00000000"},
            "JWT_SECRET_KEY",
        ),
        (
            {"inference_service_secret": "dev-only-inference-service-secret-replace-in-prod-000000"},
            "INFERENCE_SERVICE_SECRET",
        ),
        ({"inference_service_secret": STRONG_JWT}, "must differ"),
        ({"cors_origins": "https://a.example,*"}, "CORS_ORIGINS"),
        ({"debug": True}, "DEBUG"),
        (
            {"database_url": "postgresql+psycopg://tip_user:tip_password@postgres/tip_db"},
            "DATABASE_URL",
        ),
    ],
)
def test_deployed_environments_reject_template_settings(
    env: str, override: dict[str, Any], message: str
) -> None:
    base: dict[str, Any] = {
        "app_env": env,
        "jwt_secret_key": STRONG_JWT,
        "inference_service_secret": STRONG_SVC,
        "inference_mode": "remote",
        "database_url": "postgresql+psycopg://tip:a-real-secret@db/tip",
        "cors_origins": "https://talent.example",
    }
    Settings(_env_file=None, **base)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match=message):
        Settings(_env_file=None, **{**base, **override})  # type: ignore[call-arg]


def test_jwt_algorithm_cannot_be_configured_to_none() -> None:
    with pytest.raises(ValueError, match="jwt_algorithm"):
        Settings(_env_file=None, jwt_algorithm="none")  # type: ignore[call-arg, arg-type]


# --- invitation email ------------------------------------------------------------------------


def test_invitation_email_carries_the_token_only_in_the_url_fragment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[EmailMessage] = []

    class FakeSMTP:
        def __init__(self, *_a: Any, **_k: Any) -> None: ...
        def __enter__(self) -> FakeSMTP:
            return self

        def __exit__(self, *_a: Any) -> None: ...
        def starttls(self, **_k: Any) -> None: ...
        def send_message(self, msg: EmailMessage) -> None:
            sent.append(msg)

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    with _app(
        tmp_path,
        smtp_host="smtp.test",
        smtp_from="noreply@tip.test",
        public_base_url="https://tip.test",
    ) as client:
        owner = _register(client)
        resp = client.post(
            "/api/v1/organizations/invitations",
            json={"email": "new@x.ai", "role": "viewer"},
            headers=auth_headers(owner["access_token"]),
        ).json()
    assert resp["email_delivered"] is True
    assert sent[0]["To"] == "new@x.ai"
    assert f"https://tip.test/invite#token={resp['invitation_token']}" in sent[0].get_content()


def test_failed_email_delivery_is_reported_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_a: Any, **_k: Any) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr(smtplib, "SMTP", refuse)
    with _app(tmp_path, smtp_host="smtp.test", smtp_from="noreply@tip.test") as client:
        owner = _register(client)
        resp = client.post(
            "/api/v1/organizations/invitations",
            json={"email": "new@x.ai", "role": "viewer"},
            headers=auth_headers(owner["access_token"]),
        )
    assert resp.status_code == 201
    assert resp.json()["email_delivered"] is False
