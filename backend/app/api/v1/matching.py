"""Semantic Candidate-Job Matching endpoints (single, batch, async Celery, and idempotency)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, get_inference_engine, require_permission
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import NotFoundError
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.models import MatchingRequest, MatchingResult
from backend.app.repositories.talent import MatchingRepository
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.ml import (
    BatchMatchRequest,
    MatchingRequestOut,
    MatchResultOut,
    MatchScoreRequest,
)
from backend.app.services.intelligence_service import IntelligenceService
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/matching", tags=["Matching"])


def _serialize_result(r: MatchingResult) -> MatchResultOut:
    return MatchResultOut(
        id=r.id,
        matching_request_id=r.matching_request_id,
        candidate_id=r.candidate_id,
        job_id=r.job_id,
        model_version=r.model_version,
        similarity_score=r.similarity_score,
        calibrated_confidence=r.calibrated_confidence,
        calibration_target=r.calibration_target,
        explanation=r.explanation_json,
        latency_ms=r.latency_ms,
        created_at=r.created_at,
    )


def _serialize_request(req: MatchingRequest) -> MatchingRequestOut:
    return MatchingRequestOut(
        id=req.id,
        job_id=req.job_id,
        model_version=req.model_version,
        request_type=req.request_type,
        status=req.status,
        task_id=req.task_id,
        candidate_count=req.candidate_count,
        error_message=req.error_message,
        results=[_serialize_result(r) for r in req.results],
        created_at=req.created_at,
    )


@router.post("/score", response_model=MatchResultOut)
def score_single(
    payload: MatchScoreRequest,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", min_length=1, max_length=128
    ),
    auth: AuthContext = Depends(require_permission(Permission.MATCHING_RUN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> MatchResultOut:
    svc = IntelligenceService(db, settings, engine)
    reservation_id, cached = svc.reserve_idempotency(
        auth.organization_id, idempotency_key, "/matching/score", payload.model_dump(mode="json")
    )
    if cached is not None:
        return MatchResultOut.model_validate(cached)

    try:
        res = svc.score_single_match(
            auth.organization_id,
            auth.user_id,
            candidate_id=payload.candidate_id,
            job_id=payload.job_id,
            model_version=payload.model_version,
            commit=False,
        )
        out = _serialize_result(res)
        svc.complete_idempotency(reservation_id, 200, out.model_dump(mode="json"))
        return out
    except Exception:
        svc.fail_idempotency(reservation_id)
        raise


@router.post("/batch", response_model=MatchingRequestOut)
def score_batch(
    payload: BatchMatchRequest,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", min_length=1, max_length=128
    ),
    auth: AuthContext = Depends(require_permission(Permission.MATCHING_RUN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> MatchingRequestOut:
    svc = IntelligenceService(db, settings, engine)
    reservation_id, cached = svc.reserve_idempotency(
        auth.organization_id, idempotency_key, "/matching/batch", payload.model_dump(mode="json")
    )
    if cached is not None:
        return MatchingRequestOut.model_validate(cached)

    try:
        req_row = svc.batch_match(
            auth.organization_id,
            auth.user_id,
            job_id=payload.job_id,
            candidate_ids=payload.candidate_ids,
            model_version=payload.model_version,
            async_execution=payload.async_execution,
            commit=False,
            reservation_id=reservation_id,
            serialize=lambda row: _serialize_request(row).model_dump(mode="json"),
        )
        out = _serialize_request(req_row)
        if payload.async_execution:
            return out  # already committed, with its idempotent response, before publishing
        svc.complete_idempotency(reservation_id, 200, out.model_dump(mode="json"))
        return out
    except Exception:
        svc.fail_idempotency(reservation_id)
        raise


@router.get("", response_model=PaginatedResponse[MatchResultOut])
def list_matching_results(
    job_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_READ)),
    db: Session = Depends(get_db),
) -> PaginatedResponse[MatchResultOut]:
    items, total = MatchingRepository(db).list_results(
        auth.organization_id, job_id=job_id, limit=limit, offset=offset
    )
    return PaginatedResponse(
        items=[_serialize_result(r) for r in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{matching_request_id}", response_model=MatchingRequestOut)
def get_matching_request(
    matching_request_id: uuid.UUID,
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_READ)),
    db: Session = Depends(get_db),
) -> MatchingRequestOut:
    req_row = MatchingRepository(db).get_request(auth.organization_id, matching_request_id)
    if req_row is None:
        raise NotFoundError("Matching request not found.")
    return _serialize_request(req_row)
