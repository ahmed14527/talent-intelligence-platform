"""Organization membership, invitation consent, role hierarchy, and ownership transfer service.

Centralizes all F-02 authorization and transactional controls at the service boundary:
- Strict server-side role hierarchy enforcement (admins cannot assign owner or escalate).
- Privacy-preserving, single-use, expiring, org-scoped invitation workflow requiring
  explicit recipient consent (prevents cross-tenant user co-option and account enumeration).
- Controlled owner-only ownership transfer preventing accidental ownerless organizations
  or unauthorized multiple owners.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    NotFoundError,
    ValidationAppError,
)
from backend.app.core.logging import request_id_ctx
from backend.app.core.mailer import send_invitation_email
from backend.app.core.security import (
    INVITABLE_ROLES,
    Permission,
    Role,
    assert_can_assign_role,
    can_manage_target_member,
    generate_invitation_token,
    has_permission,
    hash_password,
    hash_token,
)
from backend.app.models import Membership, Organization, OrganizationInvitation, User
from backend.app.repositories.talent import AuditRepository, OrganizationRepository
from backend.app.schemas.auth import TokenPairResponse
from backend.app.schemas.common import (
    InvitationAcceptRequest,
    InvitationCreatedResponse,
    InvitationCreateRequest,
    InvitationOut,
    InvitationRegisterAcceptRequest,
    MemberOut,
    MemberRoleUpdateRequest,
    OrganizationUpdate,
    OwnershipTransferRequest,
    OwnershipTransferResponse,
)
from backend.app.services.auth_service import AuthService


class OrganizationService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.org_repo = OrganizationRepository(db)
        self.audit = AuditRepository(db)

    def _verify_live_actor_membership(self, auth: AuthContext, *, lock: bool = False) -> Membership:
        """Re-verify the actor's active membership & role from the database.

        `populate_existing` is required: the authentication dependency already loaded this row in
        the same session, so a plain SELECT would return the stale identity-map copy. With
        `lock=True` the actor cannot be demoted or removed until the mutation commits.
        """
        stmt = (
            select(Membership)
            .where(
                Membership.user_id == auth.user_id,
                Membership.organization_id == auth.organization_id,
                Membership.is_active.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        if lock:
            stmt = stmt.with_for_update(key_share=True)
        mem = self.db.scalar(stmt)
        if mem is None:
            raise AuthenticationError("Active organization membership not found.")
        return mem

    def get_current(self, organization_id: uuid.UUID) -> Organization:
        org = self.org_repo.get_by_id(organization_id)
        if org is None:
            raise NotFoundError("Organization not found.")
        return org

    def update_current(self, auth: AuthContext, payload: OrganizationUpdate) -> Organization:
        actor_mem = self._verify_live_actor_membership(auth)
        if not has_permission(actor_mem.role, Permission.ORG_MANAGE):
            raise AuthorizationError("Insufficient permissions to update organization settings.")
        org = self.get_current(auth.organization_id)
        for field, val in payload.model_dump(exclude_unset=True).items():
            setattr(org, field, val)
        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.update",
            resource_type="organization",
            resource_id=str(org.id),
            metadata={"request_id": request_id_ctx.get()},
        )
        self.db.commit()
        self.db.refresh(org)
        return org

    def list_members(self, auth: AuthContext) -> list[MemberOut]:
        self._verify_live_actor_membership(auth)
        rows = self.org_repo.list_members(auth.organization_id)
        return [
            MemberOut(
                id=m.id,
                user_id=u.id,
                email=u.email,
                full_name=u.full_name,
                role=m.role,
                is_active=m.is_active,
                created_at=m.created_at,
            )
            for m, u in rows
        ]

    def reject_direct_member_creation(self, auth: AuthContext, attempted_role: str) -> None:
        """Block legacy unconsented direct member attachment to eliminate co-option & enumeration."""
        actor_mem = self._verify_live_actor_membership(auth)
        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.direct_member_add_blocked",
            resource_type="membership",
            metadata={
                "actor_role": actor_mem.role,
                "attempted_role": attempted_role,
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()
        raise AuthorizationError(
            "Direct member creation is disabled to prevent cross-tenant user co-option and account "
            "enumeration. Create a consent-based invitation via POST /api/v1/organizations/invitations."
        )

    def create_invitation(
        self, auth: AuthContext, payload: InvitationCreateRequest
    ) -> InvitationCreatedResponse:
        """Create a privacy-preserving, single-use, expiring org-scoped invitation.

        Does NOT query the global `users` table during creation so the HTTP status,
        response body, and timing never disclose whether the email exists in another tenant.
        """
        actor_mem = self._verify_live_actor_membership(auth)
        if not has_permission(actor_mem.role, Permission.MEMBERS_MANAGE):
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.invitation_denied",
                resource_type="organization_invitation",
                metadata={
                    "actor_role": actor_mem.role,
                    "requested_role": payload.role,
                    "reason": "missing_members_manage_permission",
                    "request_id": request_id_ctx.get(),
                },
            )
            self.db.commit()
            raise AuthorizationError("Insufficient permissions to invite organization members.")

        try:
            validated_role = assert_can_assign_role(actor_mem.role, payload.role)
        except AuthorizationError:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.invitation_role_denied",
                resource_type="organization_invitation",
                metadata={
                    "actor_role": actor_mem.role,
                    "requested_role": payload.role,
                    "request_id": request_id_ctx.get(),
                },
            )
            self.db.commit()
            raise

        normalized_email = str(payload.email).strip().lower()
        raw_token, token_digest = generate_invitation_token()
        now = datetime.now(UTC)
        expires_at = now + timedelta(hours=payload.expires_in_hours)

        invitation = OrganizationInvitation(
            organization_id=auth.organization_id,
            invited_email=normalized_email,
            role=validated_role.value,
            token_hash=token_digest,
            invited_by_user_id=auth.user_id,
            status="pending",
            expires_at=expires_at,
        )
        self.db.add(invitation)
        self.db.flush()

        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.invitation_created",
            resource_type="organization_invitation",
            resource_id=str(invitation.id),
            metadata={
                "role": validated_role.value,
                "expires_at": expires_at.isoformat(),
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()
        self.db.refresh(invitation)

        delivered = send_invitation_email(
            self.settings,
            recipient=normalized_email,
            organization_name=auth.organization_name,
            role=validated_role.value,
            raw_token=raw_token,
            expires_at=expires_at,
        )
        exposed_token = raw_token if self.settings.app_env in ("development", "test") else None
        return InvitationCreatedResponse(
            id=invitation.id,
            organization_id=invitation.organization_id,
            invited_email=invitation.invited_email,
            role=invitation.role,
            status=invitation.status,
            expires_at=invitation.expires_at,
            invitation_token=exposed_token,
            email_delivered=delivered,
            message="Invitation created. Membership is granted only after explicit recipient acceptance.",
        )

    def list_invitations(self, auth: AuthContext, limit: int = 50) -> list[InvitationOut]:
        actor_mem = self._verify_live_actor_membership(auth)
        if not has_permission(actor_mem.role, Permission.MEMBERS_MANAGE):
            raise AuthorizationError("Insufficient permissions to view organization invitations.")
        stmt = (
            select(OrganizationInvitation)
            .where(OrganizationInvitation.organization_id == auth.organization_id)
            .order_by(OrganizationInvitation.created_at.desc())
            .limit(min(max(1, limit), 100))
        )
        items = list(self.db.scalars(stmt).all())
        return [InvitationOut.model_validate(i) for i in items]

    def revoke_invitation(self, auth: AuthContext, invitation_id: uuid.UUID) -> InvitationOut:
        actor_mem = self._verify_live_actor_membership(auth)
        if not has_permission(actor_mem.role, Permission.MEMBERS_MANAGE):
            raise AuthorizationError("Insufficient permissions to revoke invitations.")

        inv = self.db.scalar(
            select(OrganizationInvitation).where(
                OrganizationInvitation.id == invitation_id,
                OrganizationInvitation.organization_id == auth.organization_id,
            )
        )
        if inv is None:
            raise NotFoundError("Invitation not found.")
        if not can_manage_target_member(actor_mem.role, inv.role):
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.invitation_revoke_denied",
                resource_type="organization_invitation",
                resource_id=str(inv.id),
                metadata={
                    "actor_role": actor_mem.role,
                    "invitation_role": inv.role,
                    "request_id": request_id_ctx.get(),
                },
            )
            self.db.commit()
            raise AuthorizationError(
                f"Role '{actor_mem.role}' cannot revoke an invitation for role '{inv.role}'."
            )
        if inv.status != "pending":
            raise ConflictError(f"Cannot revoke invitation in status '{inv.status}'.")

        # Conditional transition: a concurrent acceptance must not be overwritten as "revoked"
        revoked = cast(
            CursorResult[Any],
            self.db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id == inv.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="revoked", revoked_at=datetime.now(UTC))
            ),
        )
        if (revoked.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError("Invitation was accepted or changed concurrently.")
        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.invitation_revoked",
            resource_type="organization_invitation",
            resource_id=str(inv.id),
            metadata={"request_id": request_id_ctx.get()},
        )
        self.db.commit()
        self.db.refresh(inv)
        return InvitationOut.model_validate(inv)

    def _validate_pending_invitation(self, raw_token: str) -> OrganizationInvitation:
        digest = hash_token(raw_token)
        inv = self.db.scalar(
            select(OrganizationInvitation).where(OrganizationInvitation.token_hash == digest)
        )
        if inv is None:
            raise ValidationAppError("Invitation token is invalid or no longer active.")

        if inv.status != "pending":
            raise ValidationAppError("Invitation token is invalid or no longer active.")

        now = datetime.now(UTC)
        expires_at = inv.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= now:
            self.db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id == inv.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="expired")
            )
            self.db.commit()
            raise ValidationAppError("Invitation token has expired.")

        try:
            role_enum = Role(inv.role)
        except ValueError as exc:
            raise AuthorizationError("Invitation role is invalid.") from exc
        if role_enum not in INVITABLE_ROLES:
            raise AuthorizationError("Invitation role is not permitted.")

        return inv

    def accept_invitation_authenticated(
        self, auth: AuthContext, payload: InvitationAcceptRequest
    ) -> MemberOut:
        """Accept a pending invitation as an already-authenticated user.

        Verifies intended recipient email match, organization validity, single-use
        atomic transition, and non-owner role policy. Never mutates memberships in
        other organizations.
        """
        inv = self._validate_pending_invitation(payload.token)

        user = self.db.get(User, auth.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Authenticated user account is inactive.")

        if user.email.strip().lower() != inv.invited_email.strip().lower():
            self.audit.record(
                organization_id=inv.organization_id,
                actor_user_id=user.id,
                action="organization.invitation_accept_denied",
                resource_type="organization_invitation",
                resource_id=str(inv.id),
                metadata={
                    "reason": "recipient_email_mismatch",
                    "request_id": request_id_ctx.get(),
                },
            )
            self.db.commit()
            raise AuthorizationError("This invitation was issued for a different account.")

        org = self.db.get(Organization, inv.organization_id)
        if org is None or not org.is_active:
            raise ValidationAppError("Target organization is no longer active.")

        existing = self.db.scalar(
            select(Membership).where(
                Membership.user_id == user.id,
                Membership.organization_id == inv.organization_id,
            )
        )
        if existing is not None:
            raise ConflictError("User is already a member of this organization.")

        now = datetime.now(UTC)
        claimed = cast(
            CursorResult[Any],
            self.db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id == inv.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="accepted", accepted_at=now, accepted_by_user_id=user.id)
            ),
        )
        if (claimed.rowcount or 0) != 1:
            self.db.rollback()
            raise ValidationAppError("Invitation token is invalid or no longer active.")

        mem = Membership(
            user_id=user.id,
            organization_id=inv.organization_id,
            role=inv.role,
            is_active=True,
        )
        self.db.add(mem)
        try:
            self.db.flush()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("User is already a member of this organization.") from exc

        self.audit.record(
            organization_id=inv.organization_id,
            actor_user_id=user.id,
            action="organization.invitation_accepted",
            resource_type="membership",
            resource_id=str(mem.id),
            metadata={
                "invitation_id": str(inv.id),
                "role": mem.role,
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()
        self.db.refresh(mem)

        return MemberOut(
            id=mem.id,
            user_id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=mem.role,
            is_active=mem.is_active,
            created_at=mem.created_at,
        )

    def register_and_accept_invitation(
        self, payload: InvitationRegisterAcceptRequest, ip_address: str | None = None
    ) -> TokenPairResponse:
        """Allow an invited new user to create their own account and accept in one transaction."""
        inv = self._validate_pending_invitation(payload.token)
        org = self.db.get(Organization, inv.organization_id)
        if org is None or not org.is_active:
            raise ValidationAppError("Target organization is no longer active.")

        existing_user = self.db.scalar(select(User).where(User.email == inv.invited_email))
        if existing_user is not None:
            raise ConflictError(
                "An account for this invited email already exists. "
                "Sign in and accept the invitation via POST /api/v1/organizations/invitations/accept."
            )

        now = datetime.now(UTC)
        claimed = cast(
            CursorResult[Any],
            self.db.execute(
                update(OrganizationInvitation)
                .where(
                    OrganizationInvitation.id == inv.id,
                    OrganizationInvitation.status == "pending",
                )
                .values(status="accepted", accepted_at=now)
            ),
        )
        if (claimed.rowcount or 0) != 1:
            self.db.rollback()
            raise ValidationAppError("Invitation token is invalid or no longer active.")

        user = User(
            email=inv.invited_email,
            full_name=payload.full_name.strip(),
            password_hash=hash_password(payload.password),
            is_platform_admin=False,
            last_login_at=now,
        )
        self.db.add(user)
        try:
            self.db.flush()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("Account already exists for this email.") from exc

        self.db.execute(
            update(OrganizationInvitation)
            .where(OrganizationInvitation.id == inv.id)
            .values(accepted_by_user_id=user.id)
        )

        mem = Membership(
            user_id=user.id,
            organization_id=org.id,
            role=inv.role,
            is_active=True,
        )
        self.db.add(mem)
        self.db.flush()

        auth_svc = AuthService(self.db, self.settings)
        token_pair, _ = auth_svc._issue_token_pair(user=user, organization=org, role=mem.role)
        self.audit.record(
            organization_id=org.id,
            actor_user_id=user.id,
            action="organization.invitation_registered_accepted",
            resource_type="membership",
            resource_id=str(mem.id),
            metadata={
                "invitation_id": str(inv.id),
                "role": mem.role,
                "request_id": request_id_ctx.get(),
            },
            ip_address=ip_address,
        )
        self.db.commit()
        return token_pair

    def update_member_role(
        self,
        auth: AuthContext,
        membership_id: uuid.UUID,
        payload: MemberRoleUpdateRequest,
    ) -> MemberOut:
        """Update an existing organization member's role under strict hierarchy enforcement."""
        actor_mem = self._verify_live_actor_membership(auth, lock=True)
        if not has_permission(actor_mem.role, Permission.MEMBERS_MANAGE):
            raise AuthorizationError("Insufficient permissions to update member roles.")

        target_row = self.db.execute(
            select(Membership, User)
            .join(User, User.id == Membership.user_id)
            .where(
                Membership.id == membership_id,
                Membership.organization_id == auth.organization_id,
            )
            .execution_options(populate_existing=True)
        ).first()
        if target_row is None:
            raise NotFoundError("Organization membership not found.")

        target_mem, target_user = target_row

        if target_mem.user_id == auth.user_id:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.member_role_update_denied",
                resource_type="membership",
                resource_id=str(target_mem.id),
                metadata={"reason": "self_role_modification_forbidden", "requested_role": payload.role},
            )
            self.db.commit()
            raise AuthorizationError("Users cannot modify their own organization role.")

        if target_mem.role == Role.OWNER.value or not can_manage_target_member(
            actor_mem.role, target_mem.role
        ):
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.member_role_update_denied",
                resource_type="membership",
                resource_id=str(target_mem.id),
                metadata={
                    "reason": "insufficient_role_hierarchy",
                    "actor_role": actor_mem.role,
                    "target_current_role": target_mem.role,
                    "requested_role": payload.role,
                },
            )
            self.db.commit()
            raise AuthorizationError(
                f"Role '{actor_mem.role}' cannot modify a member with role '{target_mem.role}'."
            )

        try:
            validated_new_role = assert_can_assign_role(actor_mem.role, payload.role)
        except AuthorizationError:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.member_role_update_denied",
                resource_type="membership",
                resource_id=str(target_mem.id),
                metadata={
                    "reason": "disallowed_target_role",
                    "actor_role": actor_mem.role,
                    "requested_role": payload.role,
                },
            )
            self.db.commit()
            raise

        previous_role = target_mem.role
        # Conditional on the role that was authorized above: if ownership was transferred to this
        # member meanwhile, an unconditional write would demote the new (and only) owner.
        updated = cast(
            CursorResult[Any],
            self.db.execute(
                update(Membership)
                .where(
                    Membership.id == target_mem.id,
                    Membership.organization_id == auth.organization_id,
                    Membership.role == previous_role,
                )
                .values(role=validated_new_role.value)
            ),
        )
        if (updated.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError("Member was modified concurrently. Please reload and retry.")
        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.member_role_updated",
            resource_type="membership",
            resource_id=str(target_mem.id),
            metadata={
                "target_user_id": str(target_user.id),
                "previous_role": previous_role,
                "new_role": validated_new_role.value,
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()
        self.db.refresh(target_mem)

        return MemberOut(
            id=target_mem.id,
            user_id=target_user.id,
            email=target_user.email,
            full_name=target_user.full_name,
            role=target_mem.role,
            is_active=target_mem.is_active,
            created_at=target_mem.created_at,
        )

    def remove_member(self, auth: AuthContext, membership_id: uuid.UUID) -> None:
        """Remove a member strictly from `auth.organization_id` without affecting other orgs."""
        actor_mem = self._verify_live_actor_membership(auth, lock=True)
        if not has_permission(actor_mem.role, Permission.MEMBERS_MANAGE):
            raise AuthorizationError("Insufficient permissions to remove organization members.")

        target_mem = self.db.scalar(
            select(Membership)
            .where(
                Membership.id == membership_id,
                Membership.organization_id == auth.organization_id,
            )
            .execution_options(populate_existing=True)
        )
        if target_mem is None:
            raise NotFoundError("Organization membership not found.")

        if target_mem.user_id == auth.user_id:
            raise AuthorizationError("Cannot remove your own active membership.")

        if target_mem.role == Role.OWNER.value:
            raise AuthorizationError(
                "Organization owners cannot be removed directly. Transfer ownership first."
            )

        if not can_manage_target_member(actor_mem.role, target_mem.role):
            raise AuthorizationError(
                f"Role '{actor_mem.role}' cannot remove a member with role '{target_mem.role}'."
            )

        target_user_id = target_mem.user_id
        target_role = target_mem.role
        # Revoke first (takes the user's session lock) so an in-flight refresh cannot outlive removal
        AuthService(self.db, self.settings).revoke_organization_sessions(
            target_user_id, auth.organization_id
        )
        removed = cast(
            CursorResult[Any],
            self.db.execute(
                delete(Membership).where(
                    Membership.id == membership_id,
                    Membership.organization_id == auth.organization_id,
                    Membership.role == target_role,
                )
            ),
        )
        if (removed.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError("Member was modified concurrently. Please reload and retry.")
        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.member_removed",
            resource_type="membership",
            resource_id=str(membership_id),
            metadata={
                "removed_user_id": str(target_user_id),
                "removed_role": target_role,
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()

    def transfer_ownership(
        self, auth: AuthContext, payload: OwnershipTransferRequest
    ) -> OwnershipTransferResponse:
        """Controlled, atomic, owner-only organization ownership transfer.

        Guarantees:
        - Only an active organization `owner` may transfer ownership.
        - Target must already be an active member of the same organization.
        - Atomic conditional UPDATE prevents concurrent double-transfer inconsistencies
          and ensures the organization never becomes ownerless.
        """
        actor_mem = self._verify_live_actor_membership(auth, lock=True)
        if actor_mem.role != Role.OWNER.value:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="organization.ownership_transfer_denied",
                resource_type="organization",
                resource_id=str(auth.organization_id),
                metadata={
                    "actor_role": actor_mem.role,
                    "target_user_id": str(payload.target_user_id),
                    "request_id": request_id_ctx.get(),
                },
            )
            self.db.commit()
            raise AuthorizationError("Only an organization owner may transfer ownership.")

        if payload.target_user_id == auth.user_id:
            raise ValidationAppError("Ownership cannot be transferred to yourself.")

        prev_new_role = assert_can_assign_role(Role.OWNER.value, payload.previous_owner_new_role)

        target_mem = self.db.scalar(
            select(Membership).where(
                Membership.organization_id == auth.organization_id,
                Membership.user_id == payload.target_user_id,
                Membership.is_active.is_(True),
            )
        )
        if target_mem is None:
            raise NotFoundError("Target user is not an active member of this organization.")

        # Atomic conditional demotion prevents concurrent transfer race conditions.
        demote = cast(
            CursorResult[Any],
            self.db.execute(
                update(Membership)
                .where(
                    Membership.id == actor_mem.id,
                    Membership.organization_id == auth.organization_id,
                    Membership.role == Role.OWNER.value,
                    Membership.is_active.is_(True),
                )
                .values(role=prev_new_role.value)
            ),
        )
        if (demote.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError("Concurrent ownership modification detected. Please retry.")

        promote = cast(
            CursorResult[Any],
            self.db.execute(
                update(Membership)
                .where(
                    Membership.id == target_mem.id,
                    Membership.organization_id == auth.organization_id,
                    Membership.is_active.is_(True),
                )
                .values(role=Role.OWNER.value)
            ),
        )
        if (promote.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError("Target membership is no longer active.")

        # Invariant check: organization must still have at least one active owner.
        owner_count = int(
            self.db.scalar(
                select(func.count(Membership.id)).where(
                    Membership.organization_id == auth.organization_id,
                    Membership.role == Role.OWNER.value,
                    Membership.is_active.is_(True),
                )
            )
            or 0
        )
        if owner_count < 1:
            self.db.rollback()
            raise ConflictError("Ownership transfer aborted to prevent an ownerless organization.")

        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="organization.ownership_transferred",
            resource_type="organization",
            resource_id=str(auth.organization_id),
            metadata={
                "previous_owner_user_id": str(auth.user_id),
                "previous_owner_new_role": prev_new_role.value,
                "new_owner_user_id": str(payload.target_user_id),
                "active_owner_count": owner_count,
                "request_id": request_id_ctx.get(),
            },
        )
        self.db.commit()

        return OwnershipTransferResponse(
            organization_id=auth.organization_id,
            previous_owner_user_id=auth.user_id,
            previous_owner_new_role=prev_new_role.value,
            new_owner_user_id=payload.target_user_id,
            message="Organization ownership transferred successfully.",
        )
