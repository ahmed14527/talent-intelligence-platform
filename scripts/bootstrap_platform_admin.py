"""Secure out-of-band CLI to grant or revoke platform administrator capability (F-01).

Never exposes an unauthenticated HTTP route and contains zero hardcoded credentials.
Requires direct operator database access and records every grant/revocation in `audit_events`.

Usage:
    python scripts/bootstrap_platform_admin.py --email ops@company.com --action grant --reason "Initial platform admin bootstrap"
    python scripts/bootstrap_platform_admin.py --email ops@company.com --action revoke --reason "Role offboarding"
"""

from __future__ import annotations

import argparse
import json
import sys

from sqlalchemy import select

from backend.app.core.config import get_settings
from backend.app.database.session import get_session_factory, init_db_engine
from backend.app.models import User
from backend.app.repositories.talent import AuditRepository


def set_platform_admin(
    *,
    email: str,
    grant: bool,
    reason: str,
    database_url: str | None = None,
) -> dict[str, object]:
    settings = get_settings()
    init_db_engine(database_url or settings.database_url)
    db = get_session_factory()()
    try:
        norm_email = email.strip().lower()
        user = db.scalar(select(User).where(User.email == norm_email))
        if user is None:
            raise ValueError(f"User '{norm_email}' does not exist. Register the account first.")
        if not user.is_active:
            raise ValueError(f"User '{norm_email}' is inactive.")

        previous_state = bool(user.is_platform_admin)
        user.is_platform_admin = grant
        action = "platform.admin_granted" if grant else "platform.admin_revoked"
        AuditRepository(db).record(
            organization_id=None,
            actor_user_id=user.id,
            action=action,
            resource_type="user",
            resource_id=str(user.id),
            metadata={
                "previous_is_platform_admin": previous_state,
                "new_is_platform_admin": grant,
                "reason": reason.strip()[:300],
                "channel": "cli_bootstrap",
            },
        )
        db.commit()
        return {
            "user_id": str(user.id),
            "is_platform_admin": user.is_platform_admin,
            "action": action,
        }
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Grant or revoke platform administrator privilege.")
    parser.add_argument("--email", required=True, help="Existing active user email")
    parser.add_argument("--action", choices=["grant", "revoke"], required=True)
    parser.add_argument("--reason", required=True, help="Audited operational reason")
    parser.add_argument("--database-url", default=None, help="Optional database URL override")
    args = parser.parse_args()

    try:
        result = set_platform_admin(
            email=args.email,
            grant=(args.action == "grant"),
            reason=args.reason,
            database_url=args.database_url,
        )
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
