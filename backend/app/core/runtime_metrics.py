"""Shared infrastructure gauges collected at scrape time (queue, worker, Redis, database)."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterable
from datetime import UTC
from typing import Any

import redis
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import Settings
from backend.app.database.session import check_database_health, get_engine, get_session_factory
from backend.app.models import MatchingRequest

WORKER_HEARTBEAT_KEY = "tip:worker:heartbeat"
DRIFT_PSI_KEY = "tip:metrics:drift:matching:psi"
_CACHE_SECONDS = 5.0


class InfrastructureCollector(Collector):
    """Probe dependencies with short timeouts; results are cached between close scrapes."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._cached: tuple[float, list[Metric]] | None = None
        timeout = settings.redis_socket_timeout_seconds
        self._uses_redis = settings.rate_limit_backend == "redis"
        self._app_redis = self._client(settings.redis_url, timeout)
        self._broker = self._client(settings.celery_broker_url, timeout)

    @staticmethod
    def _client(url: str, timeout: float) -> redis.Redis | None:
        if not url.startswith(("redis://", "rediss://")):
            return None
        client: redis.Redis = redis.Redis.from_url(
            url, socket_connect_timeout=timeout, socket_timeout=timeout
        )
        return client

    def collect(self) -> Iterable[Metric]:
        with self._lock:
            now = time.monotonic()
            if self._cached is None or now - self._cached[0] > _CACHE_SECONDS:
                self._cached = (now, self._probe())
            return self._cached[1]

    def _probe(self) -> list[Metric]:
        metrics: list[Metric] = []

        def gauge(name: str, doc: str, value: float) -> None:
            family = GaugeMetricFamily(name, doc)
            family.add_metric([], value)
            metrics.append(family)

        database_up = check_database_health()
        gauge("tip_postgres_up", "Database reachable from the API (1/0)", float(database_up))
        pool: Any = get_engine().pool
        if hasattr(pool, "checkedout"):
            gauge(
                "tip_db_pool_checked_out",
                "Connections in use by the scraped API process",
                float(pool.checkedout()),
            )
        if database_up:
            try:
                with get_session_factory()() as db:
                    oldest = db.scalar(
                        select(func.min(MatchingRequest.created_at)).where(
                            MatchingRequest.status == "pending"
                        )
                    )
                age = 0.0
                if oldest is not None:
                    # SQLite drops the timezone; stored values are always UTC
                    aware = oldest if oldest.tzinfo else oldest.replace(tzinfo=UTC)
                    age = max(0.0, time.time() - aware.timestamp())
                gauge("tip_celery_oldest_pending_seconds", "Age of the oldest queued batch", age)
            except SQLAlchemyError:
                pass

        if self._uses_redis:
            self._probe_redis(gauge)
        if self._settings.clamav_enabled or self._settings.app_env in ("staging", "production"):
            gauge("tip_clamav_up", "ClamAV daemon answers PING (1/0)", float(self._clamav_up()))
        return metrics

    def _probe_redis(self, gauge: Any) -> None:
        if self._app_redis is None or self._broker is None:
            return
        try:
            heartbeat = self._app_redis.get(WORKER_HEARTBEAT_KEY)
            drift = self._app_redis.get(DRIFT_PSI_KEY)
            queued = self._broker.llen("celery")
            unacked = self._broker.hlen("unacked")
        except (RedisError, OSError, TimeoutError):
            gauge("tip_redis_up", "Redis reachable from the API (1/0)", 0.0)
            return
        gauge("tip_redis_up", "Redis reachable from the API (1/0)", 1.0)
        gauge("tip_celery_queue_depth", "Tasks waiting in the default queue", float(queued))  # type: ignore[arg-type]
        gauge("tip_celery_unacked_tasks", "Tasks delivered but unfinished", float(unacked))  # type: ignore[arg-type]
        if heartbeat is not None:
            age = max(0.0, time.time() - float(heartbeat))  # type: ignore[arg-type]
            gauge("tip_celery_worker_heartbeat_age_seconds", "Age of the last worker heartbeat", age)
        if drift is not None:
            gauge("tip_ml_matching_drift_psi", "Score drift of the active matching model", float(drift))  # type: ignore[arg-type]

    def _clamav_up(self) -> bool:
        address = (self._settings.clamav_host, self._settings.clamav_port)
        try:
            with socket.create_connection(address, timeout=2.0) as sock:
                sock.settimeout(2.0)
                sock.sendall(b"zPING\x00")
                return sock.recv(16).startswith(b"PONG")
        except OSError:
            return False
