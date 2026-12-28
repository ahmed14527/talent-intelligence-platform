"""Scheduled housekeeping (Celery beat). Every task is idempotent and safe to run twice."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import redis
from sqlalchemy import CursorResult, delete, select, update
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.core.runtime_metrics import DRIFT_PSI_KEY, WORKER_HEARTBEAT_KEY
from backend.app.database.session import get_session_factory
from backend.app.models import (
    Candidate,
    IdempotencyKey,
    InferenceLog,
    MatchingRequest,
    RefreshToken,
)
from backend.app.workers.celery_app import celery_app
from backend.app.workers.tasks import _get_worker_engine
from ml.monitoring.drift import MIN_DRIFT_SAMPLES, run_drift_analysis

logger = get_logger(__name__)

_DELETE_BATCH = 5000
_ORPHAN_MIN_AGE_SECONDS = 3600


def _redis_client() -> redis.Redis:
    cfg = get_settings()
    client: redis.Redis = redis.Redis.from_url(
        cfg.redis_url,
        socket_connect_timeout=cfg.redis_socket_timeout_seconds,
        socket_timeout=cfg.redis_socket_timeout_seconds,
    )
    return client


def _delete_in_batches(db: Session, model: Any, condition: Any) -> int:
    """Delete in short transactions so a large backlog never holds long locks."""
    total = 0
    while True:
        ids: list[uuid.UUID] = list(db.scalars(select(model.id).where(condition).limit(_DELETE_BATCH)).all())
        if not ids:
            return total
        db.execute(
            delete(model).where(model.id.in_(ids)).execution_options(synchronize_session=False)
        )
        db.commit()
        total += len(ids)


@celery_app.task(name="tip.maintenance.heartbeat")
def heartbeat() -> None:
    """Prove that beat, the broker, and a worker are all functioning end to end."""
    with _redis_client() as client:
        client.set(WORKER_HEARTBEAT_KEY, time.time(), ex=86400)


@celery_app.task(name="tip.maintenance.fail_stale_matching_requests")
def fail_stale_matching_requests() -> int:
    """Fail requests whose task was lost, so clients do not poll "pending" forever."""
    cutoff = datetime.now(UTC) - timedelta(seconds=get_settings().matching_request_stale_seconds)
    with get_session_factory()() as db:
        result = cast(
            CursorResult[Any],
            db.execute(
                update(MatchingRequest)
                .where(
                    MatchingRequest.status.in_(("pending", "running")),
                    MatchingRequest.updated_at < cutoff,
                )
                .values(
                    status="failed",
                    error_message="Processing did not finish in time. Please submit it again.",
                )
                .execution_options(synchronize_session=False)
            ),
        )
        db.commit()
        count = int(result.rowcount or 0)
    if count:
        logger.warning("Failed stale matching requests", extra={"extra_data": {"count": count}})
    return count


@celery_app.task(name="tip.maintenance.purge_expired_records")
def purge_expired_records() -> dict[str, int]:
    """Drop long-expired refresh tokens and idempotency keys past their retention window."""
    cfg = get_settings()
    now = datetime.now(UTC)
    with get_session_factory()() as db:
        deleted = {
            "refresh_tokens": _delete_in_batches(
                db,
                RefreshToken,
                RefreshToken.expires_at < now - timedelta(days=cfg.refresh_token_retention_days),
            ),
            "idempotency_keys": _delete_in_batches(
                db,
                IdempotencyKey,
                IdempotencyKey.created_at < now - timedelta(hours=cfg.idempotency_retention_hours),
            ),
        }
    logger.info("Purged expired records", extra={"extra_data": deleted})
    return deleted


@celery_app.task(name="tip.maintenance.purge_orphaned_uploads")
def purge_orphaned_uploads() -> int:
    """Delete resume files no candidate references (crash between file write and commit).

    Only looks inside `<uploads>/<organization uuid>/` and `.quarantine`, and only at files old
    enough that no request can still be about to reference them.
    """
    root = Path(get_settings().upload_storage_dir)
    if not root.is_dir():
        return 0
    cutoff = time.time() - _ORPHAN_MIN_AGE_SECONDS
    removed = 0
    with get_session_factory()() as db:
        for directory in root.iterdir():
            if not directory.is_dir():
                continue
            referenced: set[str] = set()
            if directory.name != ".quarantine":
                try:
                    org_id = uuid.UUID(directory.name)
                except ValueError:
                    continue
                paths = db.scalars(
                    select(Candidate.resume_storage_path).where(
                        Candidate.organization_id == org_id,
                        Candidate.resume_storage_path.is_not(None),
                    )
                ).all()
                referenced = {Path(p).name for p in paths if p}
            for file in directory.iterdir():
                try:
                    if (
                        file.is_file()
                        and file.name not in referenced
                        and file.stat().st_mtime < cutoff
                    ):
                        file.unlink()
                        removed += 1
                except OSError as exc:
                    logger.error("Orphan cleanup failed: %s", type(exc).__name__)
    if removed:
        logger.warning("Removed orphaned uploads", extra={"extra_data": {"count": removed}})
    return removed


@celery_app.task(name="tip.maintenance.compute_matching_drift")
def compute_matching_drift() -> float | None:
    """Publish platform-wide score drift (PSI) for the active matching model."""
    engine = _get_worker_engine()
    active = engine.registry.get_version("matching")
    reference = engine.reference_scores("matching")
    if active is None or not reference:
        return None
    with get_session_factory()() as db:
        summaries: list[dict[str, Any]] = list(
            db.scalars(
            select(InferenceLog.prediction_summary_json)
            .where(
                InferenceLog.model_name == "matching",
                InferenceLog.model_version == active.version,
            )
            .order_by(InferenceLog.created_at.desc())
            .limit(500)
            ).all()
        )
    scores = [float(s) for summary in summaries for s in (summary or {}).get("scores", [])]
    if len(scores) < MIN_DRIFT_SAMPLES:
        return None
    report = run_drift_analysis(
        model_name="matching",
        reference_scores=np.array(reference),
        current_scores=np.array(scores),
    )
    psi = float(report.prediction_drift.psi)
    with _redis_client() as client:
        client.set(DRIFT_PSI_KEY, psi, ex=7200)
    return psi
