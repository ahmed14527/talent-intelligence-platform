"""Authentication endpoints: register, login, refresh, logout, and current user."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, get_client_ip, get_current_auth
from backend.app.core.config import Settings, get_settings
from backend.app.core.rate_limit import DistributedRateLimiter, build_account_rate_key
from backend.app.core.security import ROLE_PERMISSIONS, Role
from backend.app.database.session import get_db
from backend.app.schemas.auth import (
    CurrentUserResponse,
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
)
from backend.app.schemas.common import MessageResponse
from backend.app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenPairResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenPairResponse:
    ip = get_client_ip(request)
    return AuthService(db, settings).register(payload, ip_address=ip)


@router.post("/login", response_model=TokenPairResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenPairResponse:
    ip = get_client_ip(request)
    # Per-IP limits alone do not stop a distributed guess against one account
    limiter: DistributedRateLimiter = request.app.state.rate_limiter
    limiter.check(
        build_account_rate_key(payload.email),
        route_category="auth",
        max_requests=limiter.login_per_account,
        window_seconds=limiter.login_window_seconds,
    )
    return AuthService(db, settings).login(
        payload.email, payload.password, payload.organization_slug, ip_address=ip
    )


@router.post("/refresh", response_model=TokenPairResponse)
def refresh_tokens(
    payload: RefreshRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenPairResponse:
    ip = get_client_ip(request)
    return AuthService(db, settings).refresh(payload.refresh_token, ip_address=ip)


@router.post("/logout", response_model=MessageResponse)
def logout(
    payload: LogoutRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MessageResponse:
    AuthService(db, settings).logout(payload.refresh_token, auth.user_id, auth.organization_id)
    return MessageResponse(message="Logged out successfully.")


@router.get("/me", response_model=CurrentUserResponse)
def me(auth: AuthContext = Depends(get_current_auth)) -> CurrentUserResponse:
    perms = sorted(p.value for p in ROLE_PERMISSIONS.get(Role(auth.role), frozenset()))
    platform_perms = sorted(p.value for p in auth.platform_permissions)
    return CurrentUserResponse(
        user_id=auth.user_id,
        email=auth.email,
        full_name=auth.full_name,
        organization_id=auth.organization_id,
        organization_name=auth.organization_name,
        role=auth.role,
        permissions=perms,
        is_platform_admin=auth.is_platform_admin,
        platform_permissions=platform_perms,
    )
