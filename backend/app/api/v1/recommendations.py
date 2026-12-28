"""Skill gap analysis and career path recommendation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, get_inference_engine, require_permission
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.schemas.ml import (
    CareerPathRequest,
    CareerPathResponse,
    SkillGapRequest,
    SkillGapResponse,
)
from backend.app.services.intelligence_service import IntelligenceService
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])


@router.post("/skill-gaps", response_model=SkillGapResponse)
def skill_gaps(
    payload: SkillGapRequest,
    auth: AuthContext = Depends(require_permission(Permission.RECOMMENDATIONS_RUN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> SkillGapResponse:
    res = IntelligenceService(db, settings, engine).analyze_skill_gaps(
        auth.organization_id,
        candidate_id=payload.candidate_id,
        job_id=payload.job_id,
        model_version=payload.model_version,
    )
    return SkillGapResponse(**res)


@router.post("/career-path", response_model=CareerPathResponse)
def career_path(
    payload: CareerPathRequest,
    auth: AuthContext = Depends(require_permission(Permission.RECOMMENDATIONS_RUN)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> CareerPathResponse:
    res = IntelligenceService(db, settings, engine).recommend_career_path(
        auth.organization_id,
        candidate_id=payload.candidate_id,
        top_k=payload.top_k,
        model_version=payload.model_version,
    )
    return CareerPathResponse(**res)
