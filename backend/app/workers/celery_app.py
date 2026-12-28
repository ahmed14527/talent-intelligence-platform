"""Celery application configuration with bounded Redis/Kombu timeouts and worker reliability (F-06)."""

from __future__ import annotations

from celery import Celery

from backend.app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "talent_intelligence_workers",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.app.workers.tasks"],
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
    task_time_limit=300,
    task_soft_time_limit=240,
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
        "visibility_timeout": 3600,
    },
    result_backend_transport_options={
        "socket_connect_timeout": _connect_timeout,
        "socket_timeout": _socket_timeout,
        "retry_on_timeout": False,
    },
)
