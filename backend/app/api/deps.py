"""FastAPI dependency injection: authentication, RBAC, tenant context, and InferenceEngine."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AuthenticationError, AuthorizationError
from backend.app.core.logging import tenant_id_ctx
from backend.app.core.security import Permission, decode_access_token, has_permission
from backend.app.database.session import get_db
from backend.app.models import Membership, Organization, User
from ml.inference.engine import InferenceEngine

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthContext:
    """Verified server-side authentication and tenant context (never client-trusted)."""

    user_id: uuid.UUID
    email: str
    full_name: str
    organization_id: uuid.UUID
    organization_name: str
    role: str


def get_current_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthContext:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Missing bearer authorization token.")

    payload = decode_access_token(credentials.credentials, settings)
    try:
        user_id = uuid.UUID(payload["sub"])
        org_id = uuid.UUID(payload["org_id"])
    except (ValueError, KeyError) as exc:
        raise AuthenticationError("Malformed token subject or organization claim.") from exc

    row = db.execute(
        select(User, Membership, Organization)
        .join(Membership, Membership.user_id == User.id)
        .join(Organization, Organization.id == Membership.organization_id)
        .where(
            User.id == user_id,
            User.is_active.is_(True),
            Membership.organization_id == org_id,
            Membership.is_active.is_(True),
            Organization.is_active.is_(True),
        )
    ).first()
    if row is None:
        raise AuthenticationError("User session or organization membership is inactive.")

    user, membership, org = row
    tenant_id_ctx.set(str(org.id))
    return AuthContext(
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        organization_id=org.id,
        organization_name=org.name,
        role=membership.role,
    )


def require_permission(permission: Permission) -> Callable[[AuthContext], AuthContext]:
    """Dependency factory enforcing RBAC permission checks."""

    def _checker(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if not has_permission(auth.role, permission):
            raise AuthorizationError(
                f"Role '{auth.role}' lacks required permission '{permission.value}'."
            )
        return auth

    return _checker


def get_inference_engine(request: Request) -> InferenceEngine:
    engine: InferenceEngine | None = getattr(request.app.state, "inference_engine", None)
    if engine is None:
        settings = get_settings()
        engine = InferenceEngine(
            registry_dir=settings.model_registry_dir,
            device=settings.inference_device,
            max_batch_size=settings.inference_max_batch_size,
            timeout_seconds=settings.inference_timeout_seconds,
            cache_max_items=settings.embedding_cache_max_items,
            cache_ttl_seconds=settings.embedding_cache_ttl_seconds,
        )
        engine.load_all_available()
        request.app.state.inference_engine = engine
    return engine
