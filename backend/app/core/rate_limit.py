"""Redis-backed distributed sliding-window rate limiter with trusted-proxy IP resolution (F-14).

Features:
- Atomic Redis Lua script (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD` + `PEXPIRE`) safe across
  multiple FastAPI worker processes and container replicas.
- Strict trusted-proxy validation (`ipaddress.ip_network`): ignores spoofed `X-Forwarded-For`
  and `X-Real-IP` headers from untrusted client IPs.
- Privacy-safe bounded key hashing (SHA-256 prefix; never stores raw emails/tokens in Redis keys).
- Explicit Redis outage policy: fail-closed (`503 ServiceUnavailableError`) on sensitive routes
  in staging/production; bounded LRU memory fallback (capped at `max_buckets`) in dev/test only.
"""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import threading
import time
from collections import OrderedDict, deque
from contextlib import suppress
from typing import Any

import redis
from fastapi import Request
from redis.exceptions import RedisError

from backend.app.core.exceptions import RateLimitError, ServiceUnavailableError
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

_ATOMIC_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local max_requests = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now_ms - window_ms)
local count = redis.call('ZCARD', key)
if count >= max_requests then
    redis.call('PEXPIRE', key, window_ms)
    return 0
end
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return 1
"""

SENSITIVE_ROUTE_CATEGORIES: frozenset[str] = frozenset({"auth", "matching", "ranking", "resume"})


def parse_trusted_networks(
    cidrs: list[str],
) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in cidrs:
        item = raw.strip()
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid trusted proxy CIDR", extra={"extra_data": {"cidr": item}})
    return nets


def _is_ip_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def is_trusted_proxy(
    remote_ip: str, trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network]
) -> bool:
    try:
        addr = ipaddress.ip_address(remote_ip.strip())
    except ValueError:
        return False
    return any(addr in net for net in trusted_networks)


def resolve_client_ip(
    request: Request,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> str:
    """Resolve client IP safely, honoring forwarded headers ONLY from explicitly trusted proxies."""
    peer_ip = request.client.host if request.client else "unknown"
    if not is_trusted_proxy(peer_ip, trusted_networks):
        return peer_ip

    xff = request.headers.get("X-Forwarded-For", "").strip()
    if xff:
        # Walk right-to-left to find the first non-trusted-proxy hop
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        for hop in reversed(hops):
            if not _is_ip_address(hop):
                # Malformed chain: nothing to the left of this hop can be trusted
                return peer_ip
            if not is_trusted_proxy(hop, trusted_networks):
                return hop
        # Every hop is an internal address: use the one appended by the nearest proxy. The
        # leftmost entry is client-controlled and would allow unlimited spoofed identities.
        return hops[-1] if hops else peer_ip

    x_real = request.headers.get("X-Real-IP", "").strip()
    if x_real and _is_ip_address(x_real):
        return x_real
    return peer_ip


def extract_route_category(path: str, api_prefix: str = "/api/v1") -> str:
    trimmed = path.removeprefix(api_prefix).strip("/")
    parts = [p for p in trimmed.split("/") if p]
    if not parts:
        return "api"
    if len(parts) >= 3 and parts[0] == "candidates" and parts[-1] == "resume":
        return "resume"
    # Unauthenticated or token-guessing invitation endpoints share the strict credential limits
    if parts[:2] == ["organizations", "invitations"] and parts[-1] in ("register", "accept"):
        return "auth"
    return parts[0]


def build_privacy_safe_rate_key(
    *,
    client_ip: str,
    route_category: str,
    actor_identity: str | None = None,
) -> str:
    """Build a bounded, privacy-preserving Redis key without raw emails or tokens."""
    raw = f"{client_ip}|{actor_identity or 'anon'}|{route_category}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"tip:rl:{route_category}:{digest}"


def build_account_rate_key(email: str) -> str:
    """Login throttle key for one account; only a digest of the address reaches Redis."""
    digest = hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:32]
    return f"tip:rl:login-account:{digest}"


class BoundedMemorySlidingWindowLimiter:
    """Thread-safe bounded-LRU in-memory sliding window limiter (for dev/test or fallback)."""

    def __init__(
        self,
        max_requests: int = 120,
        window_seconds: int = 60,
        max_buckets: int = 10000,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_buckets = max(100, max_buckets)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def check(
        self, key: str, *, max_requests: int | None = None, window_seconds: int | None = None
    ) -> None:
        limit = max_requests or self.max_requests
        now = time.monotonic()
        cutoff = now - (window_seconds or self.window_seconds)
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                raise RateLimitError("Rate limit exceeded. Please retry later.")

            bucket.append(now)

            # Evict stale/oldest buckets to prevent unbounded memory growth
            while len(self._buckets) > self.max_buckets:
                self._buckets.popitem(last=False)


class DistributedRateLimiter:
    """Redis 7 atomic sliding-window rate limiter with explicit outage policy (F-14)."""

    def __init__(
        self,
        *,
        backend: str = "redis",
        redis_url: str = "redis://localhost:6379/0",
        max_requests: int = 120,
        auth_max_requests: int = 30,
        window_seconds: int = 60,
        socket_timeout_seconds: float = 1.5,
        fail_closed_on_sensitive: bool = True,
        app_env: str = "development",
        redis_client: Any = None,
        login_per_account: int = 20,
        login_window_seconds: int = 300,
    ) -> None:
        self.login_per_account = login_per_account
        self.login_window_seconds = login_window_seconds
        self.backend = backend
        self.max_requests = max_requests
        self.auth_max_requests = auth_max_requests
        self.window_seconds = window_seconds
        self.fail_closed_on_sensitive = fail_closed_on_sensitive
        self.app_env = app_env
        self._memory = BoundedMemorySlidingWindowLimiter(
            max_requests=max_requests, window_seconds=window_seconds
        )
        self._redis: Any = redis_client
        self._lua: Any = None

        if self.backend == "redis" and self._redis is None:
            self._redis = redis.Redis.from_url(
                redis_url,
                socket_connect_timeout=socket_timeout_seconds,
                socket_timeout=socket_timeout_seconds,
                retry_on_timeout=False,
                decode_responses=True,
            )

        if self._redis is not None:
            self._lua = self._redis.register_script(_ATOMIC_SLIDING_WINDOW_LUA)

    def close(self) -> None:
        if self._redis is not None:
            with suppress(Exception):
                self._redis.close()

    def _limit_for_category(self, route_category: str) -> int:
        if route_category == "auth":
            return self.auth_max_requests
        return self.max_requests

    def ping(self) -> bool | None:
        """Return Redis reachability, or None when the memory backend is in use."""
        if self.backend != "redis" or self._redis is None:
            return None
        try:
            return bool(self._redis.ping())
        except (RedisError, OSError, TimeoutError):
            return False

    def check(
        self,
        key: str,
        *,
        route_category: str = "api",
        max_requests: int | None = None,
        window_seconds: int | None = None,
    ) -> None:
        limit = max_requests or self._limit_for_category(route_category)
        window = window_seconds or self.window_seconds
        if self.backend != "redis" or self._redis is None or self._lua is None:
            self._memory.check(key, max_requests=limit, window_seconds=window)
            return

        now_ms = int(time.time() * 1000)
        window_ms = int(window * 1000)
        member = f"{now_ms}:{secrets.token_hex(6)}"
        try:
            allowed = int(self._lua(keys=[key], args=[now_ms, window_ms, limit, member]))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning(
                "Redis rate limiter unavailable",
                extra={"extra_data": {"route_category": route_category, "error": type(exc).__name__}},
            )
            # Fail closed on sensitive endpoints in staging/production (or whenever explicitly enabled)
            if self.fail_closed_on_sensitive and route_category in SENSITIVE_ROUTE_CATEGORIES:
                raise ServiceUnavailableError(
                    "Rate limiting service is temporarily unavailable for protected endpoints."
                ) from exc
            # Bounded local fallback for non-sensitive routes
            self._memory.check(key, max_requests=limit, window_seconds=window)
            return

        if allowed != 1:
            raise RateLimitError("Rate limit exceeded. Please retry later.")
