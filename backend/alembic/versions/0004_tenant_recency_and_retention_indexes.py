"""Add tenant recency indexes and maintenance (retention) indexes.

Additive only: no table rewrite and no data change. On PostgreSQL indexes are built
CONCURRENTLY so writes are not blocked on populated tables.

Revision ID: 0004_recency_retention_idx
Revises: 0003_f05_f06_concurrency
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_recency_retention_idx"
down_revision: str | None = "0003_f05_f06_concurrency"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEXES: tuple[tuple[str, str, list[str]], ...] = (
    ("ix_matching_results_org_created", "matching_results", ["organization_id", "created_at"]),
    ("ix_inference_logs_org_created", "inference_logs", ["organization_id", "created_at"]),
    ("ix_audit_events_org_created", "audit_events", ["organization_id", "created_at"]),
    ("ix_matching_requests_status_updated", "matching_requests", ["status", "updated_at"]),
    ("ix_idempotency_keys_created", "idempotency_keys", ["created_at"]),
    ("ix_refresh_tokens_expires", "refresh_tokens", ["expires_at"]),
)


def _existing(table: str) -> set[str | None]:
    return {ix["name"] for ix in sa.inspect(op.get_bind()).get_indexes(table)}


def upgrade() -> None:
    pending = [spec for spec in _INDEXES if spec[0] not in _existing(spec[1])]
    if op.get_bind().dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            for name, table, columns in pending:
                op.create_index(
                    name, table, columns, postgresql_concurrently=True, if_not_exists=True
                )
    else:
        for name, table, columns in pending:
            op.create_index(name, table, columns)


def downgrade() -> None:
    for name, table, _columns in reversed(_INDEXES):
        if name in _existing(table):
            op.drop_index(name, table_name=table)
