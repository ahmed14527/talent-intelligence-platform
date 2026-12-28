"""Short-lived signed service-to-service JWT authentication for ML Inference (F-10)."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

SERVICE_TOKEN_ISSUER = "tip-backend"
SERVICE_TOKEN_AUDIENCE = "tip-ml-inference"
SERVICE_TOKEN_SCOPE_INFER = "ml:infer"
SERVICE_TOKEN_ALGORITHM = "HS256"


class ServiceAuthError(PermissionError):
    """Raised when a service-to-service token is missing, invalid, expired, or lacks scope."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


def create_inference_service_token(
    *,
    secret: str,
    ttl_seconds: int = 60,
    scope: str = SERVICE_TOKEN_SCOPE_INFER,
    request_id: str | None = None,
) -> str:
    """Mint a short-lived HS256 service JWT scoped exclusively to ML inference."""
    if not secret or len(secret) < 32:
        raise ValueError("INFERENCE_SERVICE_SECRET must be at least 32 characters.")
    now = datetime.now(UTC)
    exp = now + timedelta(seconds=max(5, min(ttl_seconds, 300)))
    payload: dict[str, Any] = {
        "iss": SERVICE_TOKEN_ISSUER,
        "aud": SERVICE_TOKEN_AUDIENCE,
        "sub": SERVICE_TOKEN_ISSUER,
        "type": "service",
        "scope": scope,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": secrets.token_hex(16),
    }
    if request_id:
        payload["req_id"] = request_id
    return jwt.encode(payload, secret, algorithm=SERVICE_TOKEN_ALGORITHM)


def verify_inference_service_token(
    token: str,
    *,
    secret: str,
    required_scope: str = SERVICE_TOKEN_SCOPE_INFER,
) -> dict[str, Any]:
    """Validate signature, expiration, issuer, audience, token type, and scope."""
    if not secret or len(secret) < 32:
        raise ServiceAuthError("Inference service authentication is misconfigured.", status_code=503)
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            secret,
            algorithms=[SERVICE_TOKEN_ALGORITHM],
            audience=SERVICE_TOKEN_AUDIENCE,
            issuer=SERVICE_TOKEN_ISSUER,
            options={"require": ["iss", "aud", "sub", "type", "scope", "exp", "iat", "jti"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ServiceAuthError("Service token has expired.", status_code=401) from exc
    except jwt.InvalidAudienceError as exc:
        raise ServiceAuthError("Service token audience mismatch.", status_code=403) from exc
    except jwt.InvalidIssuerError as exc:
        raise ServiceAuthError("Service token issuer mismatch.", status_code=403) from exc
    except jwt.InvalidTokenError as exc:
        raise ServiceAuthError("Invalid service token.", status_code=401) from exc

    if payload.get("type") != "service":
        raise ServiceAuthError("Token is not a service-to-service credential.", status_code=403)

    scopes = str(payload.get("scope", "")).split()
    if required_scope not in scopes:
        raise ServiceAuthError(
            f"Service token lacks required scope '{required_scope}'.", status_code=403
        )
    return payload
