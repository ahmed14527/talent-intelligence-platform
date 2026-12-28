"""Candidate management and secure resume ingestion endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, require_permission
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.schemas.common import MessageResponse, PaginatedResponse
from backend.app.schemas.talent import (
    CandidateCreate,
    CandidateOut,
    CandidateUpdate,
    ResumeUploadResponse,
)
from backend.app.services.talent_service import CandidateService

router = APIRouter(prefix="/candidates", tags=["Candidates"])


@router.post("", response_model=CandidateOut, status_code=status.HTTP_201_CREATED)
def create_candidate(
    payload: CandidateCreate,
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_WRITE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> CandidateOut:
    cand = CandidateService(db, settings).create(auth.organization_id, auth.user_id, payload)
    return CandidateOut.model_validate(cand)


@router.get("", response_model=PaginatedResponse[CandidateOut])
def list_candidates(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=120),
    min_experience: float | None = Query(default=None, ge=0.0, le=60.0),
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_READ)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PaginatedResponse[CandidateOut]:
    items, total = CandidateService(db, settings).list(
        auth.organization_id,
        limit=limit,
        offset=offset,
        search=search,
        min_experience=min_experience,
    )
    return PaginatedResponse(
        items=[CandidateOut.model_validate(c) for c in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{candidate_id}", response_model=CandidateOut)
def get_candidate(
    candidate_id: uuid.UUID,
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_READ)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> CandidateOut:
    cand = CandidateService(db, settings).get(auth.organization_id, candidate_id)
    return CandidateOut.model_validate(cand)


@router.patch("/{candidate_id}", response_model=CandidateOut)
def update_candidate(
    candidate_id: uuid.UUID,
    payload: CandidateUpdate,
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_WRITE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> CandidateOut:
    cand = CandidateService(db, settings).update(
        auth.organization_id, auth.user_id, candidate_id, payload
    )
    return CandidateOut.model_validate(cand)


@router.post("/{candidate_id}/resume", response_model=ResumeUploadResponse)
def upload_resume(
    candidate_id: uuid.UUID,
    file: UploadFile = File(...),
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_WRITE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumeUploadResponse:
    # Sync handler: scanning and parsing are blocking and must not stall the event loop
    content = file.file.read(settings.max_upload_size_bytes + 1)
    return CandidateService(db, settings).upload_resume(
        auth.organization_id,
        auth.user_id,
        candidate_id,
        filename=file.filename or "resume.txt",
        content=content,
    )


@router.delete("/{candidate_id}", response_model=MessageResponse)
def delete_or_anonymize_candidate(
    candidate_id: uuid.UUID,
    hard_delete: bool = Query(default=False),
    auth: AuthContext = Depends(require_permission(Permission.CANDIDATES_DELETE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MessageResponse:
    CandidateService(db, settings).anonymize_or_delete(
        auth.organization_id, auth.user_id, candidate_id, hard_delete=hard_delete
    )
    return MessageResponse(
        message="Candidate permanently deleted." if hard_delete else "Candidate PII anonymized."
    )
