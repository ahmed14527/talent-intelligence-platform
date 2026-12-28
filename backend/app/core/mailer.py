"""Outbound SMTP delivery for organization invitations.

The single-use token is placed in the URL *fragment*, which browsers never send to servers, so
it does not reach proxy or access logs. Tokens and recipient addresses are never logged.
"""

from __future__ import annotations

import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from urllib.parse import quote

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


def _single_line(value: str) -> str:
    return " ".join(value.split())


def build_invitation_message(
    settings: Settings,
    *,
    recipient: str,
    organization_name: str,
    role: str,
    raw_token: str,
    expires_at: datetime,
) -> EmailMessage:
    link = f"{settings.public_base_url.rstrip('/')}/invite#token={quote(raw_token, safe='')}"
    org = _single_line(organization_name)
    msg = EmailMessage()
    msg["Subject"] = f"Invitation to join {org}"
    msg["From"] = settings.smtp_from or settings.smtp_username
    msg["To"] = recipient
    msg.set_content(
        f"You have been invited to join {org} on {settings.app_name} as {role}.\n\n"
        f"Accept the invitation: {link}\n\n"
        f"The link works once and expires on {expires_at:%Y-%m-%d %H:%M} UTC.\n"
        "If you did not expect this email you can ignore it.\n"
    )
    return msg


def send_invitation_email(
    settings: Settings,
    *,
    recipient: str,
    organization_name: str,
    role: str,
    raw_token: str,
    expires_at: datetime,
) -> bool:
    """Send an invitation; return False when SMTP is unconfigured or delivery fails."""
    if not settings.smtp_host:
        return False
    try:
        msg = build_invitation_message(
            settings,
            recipient=recipient,
            organization_name=organization_name,
            role=role,
            raw_token=raw_token,
            expires_at=expires_at,
        )
        timeout = settings.smtp_timeout_seconds
        if settings.smtp_security == "ssl":
            client: smtplib.SMTP = smtplib.SMTP_SSL(
                settings.smtp_host, settings.smtp_port, timeout=timeout,
                context=ssl.create_default_context(),
            )
        else:
            client = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=timeout)
        with client:
            if settings.smtp_security == "starttls":
                client.starttls(context=ssl.create_default_context())
            if settings.smtp_username:
                client.login(settings.smtp_username, settings.smtp_password)
            client.send_message(msg)
        return True
    except (smtplib.SMTPException, OSError, ValueError) as exc:
        logger.error(
            "Invitation email delivery failed",
            extra={"extra_data": {"error": type(exc).__name__}},
        )
        return False
