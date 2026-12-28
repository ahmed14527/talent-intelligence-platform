"""Security primitives: Argon2id password hashing, JWT tokens, RBAC, rate limiting, and upload guards."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import socket
import struct
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, AuthorizationError, RateLimitError

_password_hasher = PasswordHasher(
    time_cost=2,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
)


class Role(StrEnum):
    """Organization-scoped RBAC roles."""

    OWNER = "owner"
    ADMIN = "admin"
    RECRUITER = "recruiter"
    ML_ENGINEER = "ml_engineer"
    VIEWER = "viewer"


class Permission(StrEnum):
    """Fine-grained organization-scoped (tenant) RBAC permissions.

    Tenant permissions MUST NEVER authorize global cross-tenant mutations
    such as promoting models in the global ModelRegistry.
    """

    ORG_MANAGE = "org:manage"
    MEMBERS_MANAGE = "members:manage"
    CANDIDATES_READ = "candidates:read"
    CANDIDATES_WRITE = "candidates:write"
    CANDIDATES_DELETE = "candidates:delete"
    JOBS_READ = "jobs:read"
    JOBS_WRITE = "jobs:write"
    MATCHING_RUN = "matching:run"
    RANKING_RUN = "ranking:run"
    RECOMMENDATIONS_RUN = "recommendations:run"
    ML_READ = "ml:read"
    ML_MANAGE = "ml:manage"
    AUDIT_READ = "audit:read"


class PlatformPermission(StrEnum):
    """Explicit platform-level capabilities separate from tenant RBAC.

    Granted exclusively from server-controlled platform administrator records
    and never derivable from organization roles or client request payloads.
    """

    PLATFORM_MODEL_PROMOTE = "platform:model:promote"
    PLATFORM_ADMIN_MANAGE = "platform:admin:manage"


# Centralized server-side role hierarchy rank (higher = more privileged).
ROLE_HIERARCHY_RANK: dict[Role, int] = {
    Role.VIEWER: 10,
    Role.RECRUITER: 20,
    Role.ML_ENGINEER: 30,
    Role.ADMIN: 40,
    Role.OWNER: 50,
}

# Explicit assignable roles for standard membership / invitation flows.
# Role.OWNER is intentionally excluded: ownership changes MUST use the
# dedicated owner-only ownership transfer workflow.
ASSIGNABLE_ROLES_BY_ACTOR: dict[Role, frozenset[Role]] = {
    Role.OWNER: frozenset({Role.ADMIN, Role.RECRUITER, Role.ML_ENGINEER, Role.VIEWER}),
    Role.ADMIN: frozenset({Role.RECRUITER, Role.ML_ENGINEER, Role.VIEWER}),
    Role.RECRUITER: frozenset(),
    Role.ML_ENGINEER: frozenset(),
    Role.VIEWER: frozenset(),
}

INVITABLE_ROLES: frozenset[Role] = frozenset(
    {Role.ADMIN, Role.RECRUITER, Role.ML_ENGINEER, Role.VIEWER}
)


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.OWNER: frozenset(Permission),
    Role.ADMIN: frozenset(
        {
            Permission.ORG_MANAGE,
            Permission.MEMBERS_MANAGE,
            Permission.CANDIDATES_READ,
            Permission.CANDIDATES_WRITE,
            Permission.CANDIDATES_DELETE,
            Permission.JOBS_READ,
            Permission.JOBS_WRITE,
            Permission.MATCHING_RUN,
            Permission.RANKING_RUN,
            Permission.RECOMMENDATIONS_RUN,
            Permission.ML_READ,
            Permission.ML_MANAGE,
            Permission.AUDIT_READ,
        }
    ),
    Role.RECRUITER: frozenset(
        {
            Permission.CANDIDATES_READ,
            Permission.CANDIDATES_WRITE,
            Permission.JOBS_READ,
            Permission.JOBS_WRITE,
            Permission.MATCHING_RUN,
            Permission.RANKING_RUN,
            Permission.RECOMMENDATIONS_RUN,
            Permission.ML_READ,
        }
    ),
    Role.ML_ENGINEER: frozenset(
        {
            Permission.CANDIDATES_READ,
            Permission.JOBS_READ,
            Permission.MATCHING_RUN,
            Permission.RANKING_RUN,
            Permission.RECOMMENDATIONS_RUN,
            Permission.ML_READ,
            Permission.ML_MANAGE,
            Permission.AUDIT_READ,
        }
    ),
    Role.VIEWER: frozenset(
        {
            Permission.CANDIDATES_READ,
            Permission.JOBS_READ,
            Permission.ML_READ,
        }
    ),
}


def has_permission(role: str, permission: Permission) -> bool:
    """Return True if the given tenant role grants the requested tenant permission."""
    try:
        role_enum = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS[role_enum]


def get_platform_permissions(is_platform_admin: bool) -> frozenset[PlatformPermission]:
    """Resolve platform-level permissions strictly from server-side user privilege state."""
    if is_platform_admin:
        return frozenset(PlatformPermission)
    return frozenset()


def can_assign_role(actor_role: str, target_role: str) -> bool:
    """Return True iff `actor_role` is authorized to assign `target_role` via standard membership flows."""
    try:
        actor = Role(actor_role)
        target = Role(target_role)
    except ValueError:
        return False
    return target in ASSIGNABLE_ROLES_BY_ACTOR[actor]


def assert_can_assign_role(actor_role: str, target_role: str) -> Role:
    """Enforce centralized role assignment hierarchy and return validated target Role."""
    try:
        actor = Role(actor_role)
    except ValueError as exc:
        raise AuthorizationError("Invalid actor organization role.") from exc
    try:
        target = Role(target_role)
    except ValueError as exc:
        raise AuthorizationError(f"Unknown or disallowed role '{target_role}'.") from exc
    if target == Role.OWNER:
        raise AuthorizationError(
            "Organization ownership cannot be assigned through standard membership or invitation endpoints. "
            "Use the controlled ownership transfer workflow."
        )
    if target not in ASSIGNABLE_ROLES_BY_ACTOR[actor]:
        raise AuthorizationError(
            f"Role '{actor.value}' is not authorized to assign role '{target.value}'."
        )
    return target


def can_manage_target_member(actor_role: str, target_current_role: str) -> bool:
    """Return True iff `actor_role` strictly outranks `target_current_role` and target is not owner."""
    try:
        actor = Role(actor_role)
        target = Role(target_current_role)
    except ValueError:
        return False
    if target == Role.OWNER:
        return False
    return ROLE_HIERARCHY_RANK[actor] > ROLE_HIERARCHY_RANK[target]


def generate_invitation_token() -> tuple[str, str]:
    """Generate a 256-bit single-use invitation token and its SHA-256 storage digest."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_token(raw)


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Constant-time verification of a password against its Argon2id hash."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except VerifyMismatchError:
        return False
    except Exception:
        return False


def create_access_token(
    *,
    subject: str,
    organization_id: str,
    role: str,
    settings: Settings,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token bound to a specific user and organization."""
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.access_token_expire_minutes)
    exp = now + expires_delta
    payload: dict[str, Any] = {
        "sub": subject,
        "org_id": organization_id,
        "role": role,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": secrets.token_hex(16),
    }
    if extra_claims:
        payload.update(extra_claims)
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token, int(expires_delta.total_seconds())


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and validate a JWT access token."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "org_id", "role", "exp", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Access token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid access token.") from exc

    if payload.get("type") != "access":
        raise AuthenticationError("Token type is not an access token.")
    return payload


def generate_refresh_token() -> tuple[str, str]:
    """Generate a high-entropy opaque refresh token and its SHA-256 storage hash."""
    raw = secrets.token_urlsafe(48)
    digest = hash_token(raw)
    return raw, digest


def hash_token(raw_token: str) -> str:
    """Hash opaque tokens with SHA-256 for safe database persistence."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter with Redis-compatible interface."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise RateLimitError(
                    "Rate limit exceeded. Please retry later.",
                    details={"window_seconds": self.window_seconds, "limit": self.max_requests},
                )
            bucket.append(now)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


@dataclass(frozen=True)
class ScanResult:
    clean: bool
    status: Literal["clean", "infected", "unavailable"]
    reason: str
    scanner_name: str


class ClamAVScanner:
    """Native clamd TCP INSTREAM protocol scanner client (F-11)."""

    _CHUNK_SIZE = 8192

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 3310,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_seconds = float(timeout_seconds)

    def scan_bytes(self, content: bytes, filename: str) -> ScanResult:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout_seconds) as sock:
                sock.settimeout(self.timeout_seconds)
                sock.sendall(b"zINSTREAM\x00")
                offset = 0
                total = len(content)
                while offset < total:
                    chunk = content[offset : offset + self._CHUNK_SIZE]
                    sock.sendall(struct.pack("!I", len(chunk)))
                    sock.sendall(chunk)
                    offset += len(chunk)
                sock.sendall(b"\x00\x00\x00\x00")

                response_chunks: list[bytes] = []
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    response_chunks.append(data)
                    if b"\x00" in data or b"\n" in data:
                        break

                reply = b"".join(response_chunks).replace(b"\x00", b"").decode("utf-8", errors="replace").strip()
        except OSError as exc:
            return ScanResult(
                clean=False,
                status="unavailable",
                reason=f"ClamAV scanner unreachable ({type(exc).__name__}).",
                scanner_name="clamd",
            )

        if reply.endswith("OK"):
            return ScanResult(clean=True, status="clean", reason="clean", scanner_name="clamd")
        if "FOUND" in reply:
            return ScanResult(
                clean=False,
                status="infected",
                reason=f"Malware detected by ClamAV ({reply[:160]}).",
                scanner_name="clamd",
            )
        return ScanResult(
            clean=False,
            status="unavailable",
            reason=f"Unexpected ClamAV response for '{filename}': {reply[:160]}",
            scanner_name="clamd",
        )


class MalwareScanner:
    """Upload malware scanner with ClamAV/clamd integration and fail-closed production mode (F-11)."""

    _EICAR_SIGNATURE = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"

    def __init__(
        self,
        *,
        clamav_enabled: bool = False,
        clamav_host: str = "127.0.0.1",
        clamav_port: int = 3310,
        clamav_timeout_seconds: float = 10.0,
        fail_closed: bool = False,
    ) -> None:
        self.clamav_enabled = clamav_enabled or fail_closed
        self.fail_closed = fail_closed
        self._clamav = ClamAVScanner(
            host=clamav_host, port=clamav_port, timeout_seconds=clamav_timeout_seconds
        )

    def scan_detailed(self, content: bytes, filename: str) -> ScanResult:
        """Scan bytes via ClamAV when enabled/production, or isolated dev signature checks in dev/test."""
        if self.clamav_enabled:
            return self._clamav.scan_bytes(content, filename)

        # Isolated local development/test fallback (explicitly NOT a production AV engine)
        if self._EICAR_SIGNATURE in content:
            return ScanResult(
                clean=False,
                status="infected",
                reason="Malware signature detected (EICAR test pattern).",
                scanner_name="dev_signature_fallback",
            )
        if content.startswith(b"MZ") or content.startswith(b"\x7fELF"):
            return ScanResult(
                clean=False,
                status="infected",
                reason=f"Executable binary payload rejected for file '{filename}'.",
                scanner_name="dev_signature_fallback",
            )
        return ScanResult(
            clean=True,
            status="clean",
            reason="clean",
            scanner_name="dev_signature_fallback",
        )

    def scan_bytes(self, content: bytes, filename: str) -> tuple[bool, str]:
        """Backward-compatible wrapper returning (is_clean, reason)."""
        res = self.scan_detailed(content, filename)
        return res.clean, res.reason


def validate_upload_magic_bytes(content: bytes, extension: str) -> bool:
    """Verify file magic headers match declared upload extension."""
    ext = extension.lower()
    if ext == ".pdf":
        return content.startswith(b"%PDF-")
    if ext == ".docx":
        return content.startswith(b"PK\x03\x04")
    if ext == ".txt":
        # Ensure content does not contain NUL bytes and decodes cleanly as UTF-8
        if b"\x00" in content:
            return False
        try:
            content.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False
