"""Add platform administrator flag and organization invitations table for F-01 and F-02.

Revision ID: 0002_f01_f02_security_controls
Revises: 0001_initial_schema
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from backend.app.database.base import GUID

revision: str = "0002_f01_f02_security_controls"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    user_cols = {col["name"] for col in inspector.get_columns("users")}
    if "is_platform_admin" not in user_cols:
        op.add_column(
            "users",
            sa.Column(
                "is_platform_admin",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )

    if not inspector.has_table("organization_invitations"):
        op.create_table(
            "organization_invitations",
            sa.Column("id", GUID(), nullable=False),
            sa.Column("organization_id", GUID(), nullable=False),
            sa.Column("invited_email", sa.String(length=320), nullable=False),
            sa.Column("role", sa.String(length=40), nullable=False, server_default="recruiter"),
            sa.Column("token_hash", sa.String(length=128), nullable=False),
            sa.Column("invited_by_user_id", GUID(), nullable=True),
            sa.Column("status", sa.String(length=24), nullable=False, server_default="pending"),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("accepted_by_user_id", GUID(), nullable=True),
            sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.CheckConstraint(
                "role IN ('admin', 'recruiter', 'ml_engineer', 'viewer')",
                name="ck_organization_invitations_org_invitation_non_owner_role",
            ),
            sa.CheckConstraint(
                "status IN ('pending', 'accepted', 'revoked', 'expired')",
                name="ck_organization_invitations_org_invitation_valid_status",
            ),
            sa.ForeignKeyConstraint(
                ["organization_id"],
                ["organizations.id"],
                name="fk_organization_invitations_organization_id_organizations",
                ondelete="CASCADE",
            ),
            sa.ForeignKeyConstraint(
                ["invited_by_user_id"],
                ["users.id"],
                name="fk_organization_invitations_invited_by_user_id_users",
                ondelete="SET NULL",
            ),
            sa.PrimaryKeyConstraint("id", name="pk_organization_invitations"),
            sa.UniqueConstraint("token_hash", name="uq_organization_invitations_token_hash"),
        )
        op.create_index(
            "ix_organization_invitations_organization_id",
            "organization_invitations",
            ["organization_id"],
        )
        op.create_index(
            "ix_organization_invitations_invited_email",
            "organization_invitations",
            ["invited_email"],
        )
        op.create_index(
            "ix_organization_invitations_token_hash",
            "organization_invitations",
            ["token_hash"],
        )
        op.create_index(
            "ix_org_invitations_org_email_status",
            "organization_invitations",
            ["organization_id", "invited_email", "status"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("organization_invitations"):
        op.drop_table("organization_invitations")

    user_cols = {col["name"] for col in inspector.get_columns("users")}
    if "is_platform_admin" in user_cols:
        with op.batch_alter_table("users") as batch_op:
            batch_op.drop_column("is_platform_admin")
