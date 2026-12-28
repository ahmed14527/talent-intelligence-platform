"""FastAPI dependency injection: authentication, RBAC, tenant context, and InferenceEngine."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AuthenticationError, AuthorizationError
from backend.app.core.logging import request_id_ctx, tenant_id_ctx
from backend.app.core.rate_limit import resolve_client_ip
from backend.app.core.security import (
    Permission,
    PlatformPermission,
    decode_access_token,
    get_platform_permissions,
    has_permission,
)
from backend.app.database.session import get_db
from backend.app.models import Membership, Organization, User
from backend.app.repositories.talent import AuditRepository
from ml.inference.engine import InferenceEngine

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthContext:
    """Verified server-side authentication, tenant, and platform privilege context."""

    user_id: uuid.UUID
    email: str
    full_name: str
    organization_id: uuid.UUID
    organization_name: str
    role: str
    is_platform_admin: bool = False
    platform_permissions: frozenset[PlatformPermission] = frozenset()

    def has_platform_permission(self, permission: PlatformPermission) -> bool:
        return self.is_platform_admin and permission in self.platform_permissions


def get_client_ip(request: Request) -> str:
    """Client address with the same trusted-proxy rules used by the rate limiter."""
    return resolve_client_ip(request, getattr(request.app.state, "trusted_networks", []))


def _load_auth_context(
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
    is_platform_admin = bool(user.is_platform_admin)
    return AuthContext(
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        organization_id=org.id,
        organization_name=org.name,
        role=membership.role,
        is_platform_admin=is_platform_admin,
        platform_permissions=get_platform_permissions(is_platform_admin),
    )


async def get_current_auth(
    request: Request, auth: AuthContext = Depends(_load_auth_context)
) -> AuthContext:
    """Expose the verified tenant to logs.

    Deliberately async: a context variable set in a sync dependency is lost because each sync
    callable runs in its own copied context. `request.state` carries it out to the middleware.
    """
    tenant_id_ctx.set(str(auth.organization_id))
    request.state.tenant_id = str(auth.organization_id)
    return auth


def require_permission(permission: Permission) -> Callable[[AuthContext], AuthContext]:
    """Dependency factory enforcing organization-scoped (tenant) RBAC permission checks."""

    def _checker(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if not has_permission(auth.role, permission):
            raise AuthorizationError(
                f"Role '{auth.role}' lacks required permission '{permission.value}'."
            )
        return auth

    return _checker


def require_platform_permission(
    permission: PlatformPermission,
) -> Callable[[AuthContext, Session], AuthContext]:
    """Dependency factory enforcing platform-level capability checks with denial auditing."""

    def _checker(
        auth: AuthContext = Depends(get_current_auth),
        db: Session = Depends(get_db),
    ) -> AuthContext:
        if not auth.has_platform_permission(permission):
            AuditRepository(db).record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="platform.permission_denied",
                resource_type="platform_capability",
                resource_id=permission.value,
                metadata={
                    "required_platform_permission": permission.value,
                    "actor_tenant_role": auth.role,
                    "request_id": request_id_ctx.get(),
                },
            )
            db.commit()
            raise AuthorizationError(
                f"Platform capability '{permission.value}' is required for this global operation."
            )
        return auth

    return _checker


def get_inference_engine(request: Request) -> Any:
    engine: Any = getattr(request.app.state, "inference_engine", None)
    if engine is None:
        settings = get_settings()
        if settings.inference_mode == "remote":
            from ml.inference.client import RemoteInferenceClient

            engine = RemoteInferenceClient(
                base_url=settings.inference_service_url,
                service_secret=settings.inference_service_secret,
                registry_dir=settings.model_registry_dir,
                timeout_seconds=settings.inference_timeout_seconds,
                token_ttl_seconds=settings.inference_service_token_ttl_seconds,
            )
            engine.load_all_available()
        else:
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
