"""Candidate ranking, skill gap, career path, MLOps, and organization API routers."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, get_inference_engine, require_permission
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.schemas.ml import RankCandidatesRequest, RankingResponse
from backend.app.services.intelligence_service import IntelligenceService
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/ranking", tags=["Ranking"])


@router.post("/jobs/{job_id}", response_model=RankingResponse)
def rank_candidates_for_job(
    job_id: uuid.UUID,
    payload: RankCandidatesRequest,
    auth: AuthContext = Depends(require_permission(Permission.RANKING_RUN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> RankingResponse:
    res = IntelligenceService(db, settings, engine).rank_for_job(
        auth.organization_id,
        job_id=job_id,
        candidate_ids=payload.candidate_ids,
        limit=payload.limit,
        matching_version=payload.matching_model_version,
        ranking_version=payload.ranking_model_version,
    )
    return RankingResponse(**res)
