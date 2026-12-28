"""Add atomic idempotency status and matching_results uniqueness constraint (F-05, F-06).

Revision ID: 0003_f05_f06_concurrency_idempotency
Revises: 0002_f01_f02_security_controls
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_f05_f06_concurrency"
down_revision: str | None = "0002_f01_f02_security_controls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    # 1. Add durable processing/completed/failed status to idempotency_keys
    idem_cols = {col["name"] for col in inspector.get_columns("idempotency_keys")}
    if "status" not in idem_cols:
        with op.batch_alter_table("idempotency_keys") as batch_op:
            batch_op.add_column(
                sa.Column(
                    "status",
                    sa.String(length=24),
                    nullable=False,
                    server_default="completed",
                )
            )
            batch_op.create_check_constraint(
                op.f("ck_idempotency_keys_idem_valid_status"),
                "status IN ('processing', 'completed', 'failed')",
            )

    # 2. Enforce at-most-one MatchingResult per (matching_request_id, candidate_id)
    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("matching_results")}
    if "uq_matching_results_request_candidate" not in existing_uqs:
        with op.batch_alter_table("matching_results") as batch_op:
            batch_op.create_unique_constraint(
                op.f("uq_matching_results_request_candidate"),
                ["matching_request_id", "candidate_id"],
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("matching_results")}
    if "uq_matching_results_request_candidate" in existing_uqs:
        with op.batch_alter_table("matching_results") as batch_op:
            batch_op.drop_constraint(op.f("uq_matching_results_request_candidate"), type_="unique")

    idem_cols = {col["name"] for col in inspector.get_columns("idempotency_keys")}
    if "status" in idem_cols:
        existing_cks = {
            ck["name"] for ck in inspector.get_check_constraints("idempotency_keys") if ck.get("name")
        }
        with op.batch_alter_table("idempotency_keys") as batch_op:
            if "ck_idempotency_keys_idem_valid_status" in existing_cks:
                batch_op.drop_constraint(op.f("ck_idempotency_keys_idem_valid_status"), type_="check")
            batch_op.drop_column("status")
