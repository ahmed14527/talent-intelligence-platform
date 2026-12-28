"""Common pagination, error, and organization schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator


def reject_explicit_nulls(data: Any, fields: tuple[str, ...]) -> Any:
    """Reject `null` for PATCH fields backed by NOT NULL columns (omitting them stays valid)."""
    if isinstance(data, dict):
        nulls = [f for f in fields if f in data and data[f] is None]
        if nulls:
            raise ValueError(f"Fields cannot be null: {', '.join(nulls)}")
    return data


class PaginatedResponse[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


class MessageResponse(BaseModel):
    message: str


class OrganizationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    slug: str
    is_active: bool
    data_retention_days: int
    settings_json: dict[str, Any]
    created_at: datetime


class OrganizationUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=200)
    data_retention_days: int | None = Field(default=None, ge=30, le=3650)
    settings_json: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_nulls(cls, data: Any) -> Any:
        return reject_explicit_nulls(data, ("name", "data_retention_days", "settings_json"))


class MemberInviteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=200)
    password: str = Field(..., min_length=10, max_length=128)
    role: str = Field(default="recruiter", pattern="^(admin|recruiter|ml_engineer|viewer)$")


class InvitationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    role: str = Field(default="recruiter", pattern="^(admin|recruiter|ml_engineer|viewer)$")
    expires_in_hours: int = Field(default=72, ge=1, le=336)


class InvitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    invited_email: str
    role: str
    status: str
    expires_at: datetime
    created_at: datetime


class InvitationCreatedResponse(BaseModel):
    id: uuid.UUID
    organization_id: uuid.UUID
    invited_email: str
    role: str
    status: str
    expires_at: datetime
    # Returned only in development/test; omitted (None) in staging/production where tokens
    # must be delivered out-of-band to the recipient's verified email inbox.
    invitation_token: str | None = None
    # False when SMTP is not configured or delivery failed: the invitation exists but the
    # recipient has not been notified.
    email_delivered: bool = False
    message: str


class InvitationAcceptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=20, max_length=256)


class InvitationRegisterAcceptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=20, max_length=256)
    full_name: str = Field(..., min_length=2, max_length=200)
    password: str = Field(..., min_length=10, max_length=128)


class MemberRoleUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., pattern="^(admin|recruiter|ml_engineer|viewer)$")


class OwnershipTransferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_user_id: uuid.UUID
    previous_owner_new_role: str = Field(
        default="admin", pattern="^(admin|recruiter|ml_engineer|viewer)$"
    )


class OwnershipTransferResponse(BaseModel):
    organization_id: uuid.UUID
    previous_owner_user_id: uuid.UUID
    previous_owner_new_role: str
    new_owner_user_id: uuid.UUID
    message: str


class MemberOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class AuditEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    action: str
    resource_type: str
    resource_id: str | None
    actor_user_id: uuid.UUID | None
    metadata_json: dict[str, Any]
    created_at: datetime
