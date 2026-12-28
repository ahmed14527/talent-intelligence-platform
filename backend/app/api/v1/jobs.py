"""Job description and requirement management endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, require_permission
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.schemas.common import PaginatedResponse
from backend.app.schemas.talent import JobCreate, JobOut, JobUpdate
from backend.app.services.talent_service import JobService

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.post("", response_model=JobOut, status_code=status.HTTP_201_CREATED)
def create_job(
    payload: JobCreate,
    auth: AuthContext = Depends(require_permission(Permission.JOBS_WRITE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobOut:
    job = JobService(db, settings).create(auth.organization_id, auth.user_id, payload)
    return JobOut.model_validate(job)


@router.get("", response_model=PaginatedResponse[JobOut])
def list_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, max_length=120),
    status_filter: str | None = Query(default=None, alias="status"),
    auth: AuthContext = Depends(require_permission(Permission.JOBS_READ)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PaginatedResponse[JobOut]:
    items, total = JobService(db, settings).list(
        auth.organization_id,
        limit=limit,
        offset=offset,
        search=search,
        status=status_filter,
    )
    return PaginatedResponse(
        items=[JobOut.model_validate(j) for j in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{job_id}", response_model=JobOut)
def get_job(
    job_id: uuid.UUID,
    auth: AuthContext = Depends(require_permission(Permission.JOBS_READ)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobOut:
    job = JobService(db, settings).get(auth.organization_id, job_id)
    return JobOut.model_validate(job)


@router.patch("/{job_id}", response_model=JobOut)
def update_job(
    job_id: uuid.UUID,
    payload: JobUpdate,
    auth: AuthContext = Depends(require_permission(Permission.JOBS_WRITE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JobOut:
    job = JobService(db, settings).update(auth.organization_id, auth.user_id, job_id, payload)
    return JobOut.model_validate(job)
