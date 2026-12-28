"""Observable Celery background tasks for batch matching and drift monitoring."""

from __future__ import annotations

import uuid
from typing import Any

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.database.session import get_session_factory
from backend.app.models import InferenceLog, MatchingRequest, MatchingResult
from backend.app.repositories.talent import CandidateRepository, JobRepository
from backend.app.services.intelligence_service import orm_candidate_to_payload, orm_job_to_payload
from backend.app.workers.celery_app import celery_app
from ml.inference.engine import InferenceEngine

logger = get_logger(__name__)

_worker_engine: InferenceEngine | None = None


def set_worker_engine(engine: InferenceEngine | None) -> None:
    """Allow dependency injection of a pre-initialized InferenceEngine (e.g. in tests)."""
    global _worker_engine
    _worker_engine = engine


def _get_worker_engine(registry_dir: str | None = None) -> InferenceEngine:
    global _worker_engine
    if _worker_engine is None:
        settings = get_settings()
        _worker_engine = InferenceEngine(
            registry_dir=registry_dir or settings.model_registry_dir,
            device=settings.inference_device,
            max_batch_size=settings.inference_max_batch_size,
            timeout_seconds=settings.inference_timeout_seconds,
        )
        _worker_engine.load_all_available()
    return _worker_engine


@celery_app.task(bind=True, name="tip.batch_matching")
def run_batch_matching_task(
    self: Any,
    matching_request_id: str,
    organization_id: str,
    job_id: str,
    candidate_ids: list[str],
    model_version: str | None = None,
) -> dict[str, Any]:
    """Execute batch candidate-job matching asynchronously and persist observable task status."""
    factory = get_session_factory()
    db = factory()
    org_uuid = uuid.UUID(organization_id)
    req_uuid = uuid.UUID(matching_request_id)
    job_uuid = uuid.UUID(job_id)

    try:
        req_row = db.get(MatchingRequest, req_uuid)
        if req_row is None:
            return {"status": "missing_request"}
        req_row.status = "running"
        db.commit()

        job = JobRepository(db).get_by_id(org_uuid, job_uuid)
        cands = CandidateRepository(db).get_many_by_ids(
            org_uuid, [uuid.UUID(cid) for cid in candidate_ids]
        )
        if job is None or not cands:
            req_row.status = "failed"
            req_row.error_message = "Job or candidates no longer exist."
            db.commit()
            return {"status": "failed", "reason": req_row.error_message}

        engine = _get_worker_engine()
        batch_out = engine.batch_match(
            [orm_candidate_to_payload(c) for c in cands],
            orm_job_to_payload(job),
            model_version=model_version,
        )

        scores: list[float] = []
        for item in batch_out["results"]:
            scores.append(item["calibrated_confidence"])
            db.add(
                MatchingResult(
                    organization_id=org_uuid,
                    matching_request_id=req_uuid,
                    candidate_id=uuid.UUID(item["candidate_id"]),
                    job_id=job_uuid,
                    model_version=item["model_version"],
                    similarity_score=item["similarity_score"],
                    calibrated_confidence=item["calibrated_confidence"],
                    calibration_target=item["calibration_target"],
                    explanation_json=item["explanation"],
                    latency_ms=item["latency_ms"],
                )
            )
        req_row.model_version = batch_out["model_version"]
        req_row.status = "completed"
        db.add(
            InferenceLog(
                organization_id=org_uuid,
                model_name="matching",
                model_version=batch_out["model_version"],
                task_type="async_batch_match",
                batch_size=len(cands),
                latency_ms=batch_out["total_latency_ms"],
                device=batch_out["device"],
                status="success",
                prediction_summary_json={
                    "count": len(scores),
                    "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
                    "scores": scores[:50],
                },
            )
        )
        db.commit()
        return {"status": "completed", "count": len(scores), "model_version": batch_out["model_version"]}
    except Exception as exc:
        logger.exception("Async batch matching failed", extra={"extra_data": {"request_id": matching_request_id}})
        db.rollback()
        req_row = db.get(MatchingRequest, req_uuid)
        if req_row is not None:
            req_row.status = "failed"
            req_row.error_message = str(exc)[:1000]
            db.commit()
        return {"status": "failed", "error": str(exc)}
    finally:
        db.close()
