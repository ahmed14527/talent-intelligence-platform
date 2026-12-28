"""Authentication, refresh token rotation, and multi-tenant membership service."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, ConflictError
from backend.app.core.security import (
    Role,
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_token,
    verify_dummy_password,
    verify_password,
)
from backend.app.models import Membership, Organization, RefreshToken, User
from backend.app.repositories.talent import AuditRepository
from backend.app.schemas.auth import RegisterRequest, TokenPairResponse


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:90] or "org"


class AuthService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.audit = AuditRepository(db)

    def _issue_token_pair(
        self,
        *,
        user: User,
        organization: Organization,
        role: str,
        family_id: uuid.UUID | None = None,
    ) -> tuple[TokenPairResponse, RefreshToken]:
        access_token, expires_in = create_access_token(
            subject=str(user.id),
            organization_id=str(organization.id),
            role=role,
            settings=self.settings,
        )
        raw_refresh, token_digest = generate_refresh_token()
        rt = RefreshToken(
            user_id=user.id,
            organization_id=organization.id,
            token_hash=token_digest,
            family_id=family_id or uuid.uuid4(),
            expires_at=datetime.now(UTC) + timedelta(days=self.settings.refresh_token_expire_days),
        )
        self.db.add(rt)
        self.db.flush()
        response = TokenPairResponse(
            access_token=access_token,
            refresh_token=raw_refresh,
            expires_in=expires_in,
            user_id=user.id,
            organization_id=organization.id,
            organization_name=organization.name,
            role=role,
        )
        return response, rt

    def register(self, payload: RegisterRequest, ip_address: str | None = None) -> TokenPairResponse:
        email = payload.email.strip().lower()
        existing = self.db.scalar(select(User).where(User.email == email))
        if existing is not None:
            raise ConflictError("An account with this email already exists.")

        base_slug = _slugify(payload.organization_name)
        slug = base_slug
        if self.db.scalar(select(Organization).where(Organization.slug == slug)) is not None:
            slug = f"{base_slug}-{uuid.uuid4().hex[:6]}"

        org = Organization(name=payload.organization_name.strip(), slug=slug)
        user = User(
            email=email,
            full_name=payload.full_name.strip(),
            password_hash=hash_password(payload.password),
            last_login_at=datetime.now(UTC),
        )
        self.db.add_all([org, user])
        try:
            self.db.flush()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("An account with this email already exists.") from exc

        membership = Membership(user_id=user.id, organization_id=org.id, role=Role.OWNER.value)
        self.db.add(membership)
        self.db.flush()

        token_pair, _ = self._issue_token_pair(user=user, organization=org, role=membership.role)
        self.audit.record(
            organization_id=org.id,
            actor_user_id=user.id,
            action="auth.register",
            resource_type="user",
            resource_id=str(user.id),
            metadata={"role": membership.role, "organization_slug": org.slug},
            ip_address=ip_address,
        )
        self.db.commit()
        return token_pair

    def login(
        self,
        email: str,
        password: str,
        organization_slug: str | None = None,
        ip_address: str | None = None,
    ) -> TokenPairResponse:
        norm_email = email.strip().lower()
        user = self.db.scalar(select(User).where(User.email == norm_email))
        if user is None:
            verify_dummy_password(password)
            raise AuthenticationError("Invalid email or password.")
        if not verify_password(password, user.password_hash) or not user.is_active:
            raise AuthenticationError("Invalid email or password.")

        stmt = (
            select(Membership, Organization)
            .join(Organization, Organization.id == Membership.organization_id)
            .where(
                Membership.user_id == user.id,
                Membership.is_active.is_(True),
                Organization.is_active.is_(True),
            )
        )
        if organization_slug:
            stmt = stmt.where(Organization.slug == organization_slug.strip().lower())
        row = self.db.execute(stmt.order_by(Membership.created_at.asc())).first()
        if row is None:
            raise AuthenticationError("No active organization membership found for this user.")

        membership, org = row
        user.last_login_at = datetime.now(UTC)
        token_pair, _ = self._issue_token_pair(user=user, organization=org, role=membership.role)
        self.audit.record(
            organization_id=org.id,
            actor_user_id=user.id,
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        self.db.commit()
        return token_pair

    def _lock_user_sessions(self, user_id: uuid.UUID) -> None:
        """Serialize refresh, logout, and member removal for one user (PostgreSQL row lock).

        Without it a rotation in flight can insert a new token *after* the family was revoked,
        leaving a live session behind a logout or membership removal.
        """
        self.db.execute(select(User.id).where(User.id == user_id).with_for_update(key_share=True))

    def revoke_organization_sessions(self, user_id: uuid.UUID, organization_id: uuid.UUID) -> None:
        """Revoke every live refresh token of a user in one organization (no commit)."""
        self._lock_user_sessions(user_id)
        self.db.execute(
            update(RefreshToken)
            .where(
                RefreshToken.user_id == user_id,
                RefreshToken.organization_id == organization_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=datetime.now(UTC))
            .execution_options(synchronize_session=False)
        )

    def _revoke_family(self, family_id: uuid.UUID, now: datetime) -> int:
        result = cast(
            CursorResult[Any],
            self.db.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now)
                .execution_options(synchronize_session=False)
            ),
        )
        return int(result.rowcount or 0)

    def refresh(self, raw_refresh_token: str, ip_address: str | None = None) -> TokenPairResponse:
        digest = hash_token(raw_refresh_token)
        token_row = self.db.scalar(select(RefreshToken).where(RefreshToken.token_hash == digest))
        if token_row is None:
            raise AuthenticationError("Invalid refresh token.")

        self._lock_user_sessions(token_row.user_id)
        now = datetime.now(UTC)
        # Check expiration before atomic consumption
        expires_at = token_row.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if token_row.revoked_at is None and expires_at <= now:
            self.db.execute(
                update(RefreshToken)
                .where(RefreshToken.id == token_row.id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            self.db.commit()
            raise AuthenticationError("Refresh token has expired.")

        # Atomic single-use consumption prevents concurrent PostgreSQL READ COMMITTED double-rotation
        consumed = cast(
            CursorResult[Any],
            self.db.execute(
                update(RefreshToken)
                .where(
                    RefreshToken.id == token_row.id,
                    RefreshToken.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            ),
        )
        if (consumed.rowcount or 0) != 1:
            # Refresh token reuse or concurrent race detected: revoke entire family atomically
            self._revoke_family(token_row.family_id, now)
            self.audit.record(
                organization_id=token_row.organization_id,
                actor_user_id=token_row.user_id,
                action="auth.refresh_reuse_detected",
                resource_type="refresh_token_family",
                resource_id=str(token_row.family_id),
                ip_address=ip_address,
            )
            self.db.commit()
            raise AuthenticationError("Refresh token reuse detected. Session family revoked.")

        user = self.db.get(User, token_row.user_id)
        org = self.db.get(Organization, token_row.organization_id)
        membership = self.db.scalar(
            select(Membership).where(
                Membership.user_id == token_row.user_id,
                Membership.organization_id == token_row.organization_id,
                Membership.is_active.is_(True),
            )
        )
        if user is None or not user.is_active or org is None or not org.is_active or membership is None:
            # The session can never be valid again: consume it rather than leaving it reusable
            self._revoke_family(token_row.family_id, now)
            self.db.commit()
            raise AuthenticationError("User or organization membership is no longer active.")

        token_pair, new_rt = self._issue_token_pair(
            user=user, organization=org, role=membership.role, family_id=token_row.family_id
        )
        self.db.execute(
            update(RefreshToken)
            .where(RefreshToken.id == token_row.id)
            .values(replaced_by_id=new_rt.id)
        )
        self.db.commit()
        return token_pair

    def logout(self, raw_refresh_token: str, actor_user_id: uuid.UUID, organization_id: uuid.UUID) -> None:
        digest = hash_token(raw_refresh_token)
        token_row = self.db.scalar(
            select(RefreshToken).where(
                RefreshToken.token_hash == digest, RefreshToken.user_id == actor_user_id
            )
        )
        if token_row is None:
            return
        # Revoke the whole family: another tab may already have rotated the presented token
        self._lock_user_sessions(token_row.user_id)
        if self._revoke_family(token_row.family_id, datetime.now(UTC)) > 0:
            self.audit.record(
                organization_id=organization_id,
                actor_user_id=actor_user_id,
                action="auth.logout",
                resource_type="refresh_token_family",
                resource_id=str(token_row.family_id),
            )
        self.db.commit()
