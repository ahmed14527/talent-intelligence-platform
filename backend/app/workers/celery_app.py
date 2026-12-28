"""Celery application configuration with bounded Redis/Kombu timeouts and worker reliability (F-06)."""

from __future__ import annotations

from celery import Celery

from backend.app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "talent_intelligence_workers",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.workers.tasks", "backend.app.workers.maintenance"],
)

_connect_timeout = float(settings.celery_broker_connect_timeout_seconds)
_socket_timeout = float(settings.celery_broker_socket_timeout_seconds)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Recycle children periodically to bound memory growth of long-lived ML workers
    worker_max_tasks_per_child=500,
    result_expires=86400,
    task_time_limit=settings.celery_task_time_limit_seconds,
    task_soft_time_limit=settings.celery_task_soft_time_limit_seconds,
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=False,
    # Bounded broker connection/publish timeouts so FastAPI never hangs on Redis outage (F-06)
    broker_connection_retry=False,
    broker_connection_retry_on_startup=True,
    broker_connection_max_retries=5,
    broker_connection_timeout=_connect_timeout,
    broker_transport_options={
        "socket_connect_timeout": _connect_timeout,
        "socket_timeout": _socket_timeout,
        "retry_on_timeout": False,
        "max_connections": 20,
        "visibility_timeout": settings.celery_visibility_timeout_seconds,
        # Kombu defaults (interval=10, throttle=10) delay unacked sweeps by ~100s after
        # worker restart; throttle=1 keeps bounded post-SIGKILL redelivery latency.
        "unacked_restore_interval": min(10, max(2, settings.celery_visibility_timeout_seconds // 4)),
        "unacked_restore_throttle": 1,
    },
    result_backend_transport_options={
        "socket_connect_timeout": _connect_timeout,
        "socket_timeout": _socket_timeout,
        "retry_on_timeout": False,
    },
)


def _every(task: str, seconds: int) -> dict[str, object]:
    # Expiring unconsumed runs keeps a stopped worker from building up a maintenance backlog
    return {"task": task, "schedule": float(seconds), "options": {"expires": seconds}}


celery_app.conf.beat_schedule = {
    "worker-heartbeat": _every("tip.maintenance.heartbeat", 30),
    "fail-stale-matching-requests": _every("tip.maintenance.fail_stale_matching_requests", 300),
    "purge-expired-records": _every("tip.maintenance.purge_expired_records", 3600),
    "purge-orphaned-uploads": _every("tip.maintenance.purge_orphaned_uploads", 3600),
    "compute-matching-drift": _every("tip.maintenance.compute_matching_drift", 900),
}
