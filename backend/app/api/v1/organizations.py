"""Organization settings, RBAC member management, audit log, and dashboard overview endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext, get_current_auth, get_inference_engine, require_permission
from backend.app.core.exceptions import ConflictError, NotFoundError
from backend.app.core.security import Permission, hash_password
from backend.app.database.session import get_db
from backend.app.models import Membership, User
from backend.app.repositories.talent import AuditRepository, OrganizationRepository
from backend.app.schemas.common import (
    AuditEventOut,
    MemberInviteRequest,
    MemberOut,
    OrganizationOut,
    OrganizationUpdate,
)
from backend.app.schemas.ml import DashboardOverviewResponse
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/organizations", tags=["Organizations"])


@router.get("/overview", response_model=DashboardOverviewResponse)
def dashboard_overview(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> DashboardOverviewResponse:
    org_repo = OrganizationRepository(db)
    counts = org_repo.get_dashboard_counts(auth.organization_id)
    active_models = len(engine.registry.list_models())
    recent_serialized = [
        {
            "id": str(m.id),
            "candidate_id": str(m.candidate_id),
            "job_id": str(m.job_id),
            "model_version": m.model_version,
            "similarity_score": m.similarity_score,
            "calibrated_confidence": m.calibrated_confidence,
            "latency_ms": m.latency_ms,
            "created_at": m.created_at.isoformat(),
        }
        for m in counts["recent_matches"]
    ]
    return DashboardOverviewResponse(
        organization_name=auth.organization_name,
        candidates_count=counts["candidates_count"],
        jobs_count=counts["jobs_count"],
        open_jobs_count=counts["open_jobs_count"],
        matching_runs_count=counts["matching_runs_count"],
        avg_calibrated_confidence=counts["avg_calibrated_confidence"],
        active_models_count=active_models,
        recent_matches=recent_serialized,
        data_origins_present=counts["data_origins_present"],
    )


@router.get("/current", response_model=OrganizationOut)
def get_current_organization(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> OrganizationOut:
    org = OrganizationRepository(db).get_by_id(auth.organization_id)
    if org is None:
        raise NotFoundError("Organization not found.")
    return OrganizationOut.model_validate(org)


@router.patch("/current", response_model=OrganizationOut)
def update_current_organization(
    payload: OrganizationUpdate,
    auth: AuthContext = Depends(require_permission(Permission.ORG_MANAGE)),
    db: Session = Depends(get_db),
) -> OrganizationOut:
    org = OrganizationRepository(db).get_by_id(auth.organization_id)
    if org is None:
        raise NotFoundError("Organization not found.")
    for field, val in payload.model_dump(exclude_unset=True).items():
        setattr(org, field, val)
    AuditRepository(db).record(
        organization_id=auth.organization_id,
        actor_user_id=auth.user_id,
        action="organization.update",
        resource_type="organization",
        resource_id=str(org.id),
    )
    db.commit()
    db.refresh(org)
    return OrganizationOut.model_validate(org)


@router.get("/members", response_model=list[MemberOut])
def list_members(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
) -> list[MemberOut]:
    rows = OrganizationRepository(db).list_members(auth.organization_id)
    return [
        MemberOut(
            id=m.id,
            user_id=u.id,
            email=u.email,
            full_name=u.full_name,
            role=m.role,
            is_active=m.is_active,
            created_at=m.created_at,
        )
        for m, u in rows
    ]


@router.post("/members", response_model=MemberOut, status_code=status.HTTP_201_CREATED)
def add_member(
    payload: MemberInviteRequest,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
) -> MemberOut:
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        user = User(
            email=email,
            full_name=payload.full_name.strip(),
            password_hash=hash_password(payload.password),
        )
        db.add(user)
        db.flush()

    existing_mem = db.scalar(
        select(Membership).where(
            Membership.user_id == user.id,
            Membership.organization_id == auth.organization_id,
        )
    )
    if existing_mem is not None:
        raise ConflictError("User is already a member of this organization.")

    mem = Membership(
        user_id=user.id,
        organization_id=auth.organization_id,
        role=payload.role,
    )
    db.add(mem)
    AuditRepository(db).record(
        organization_id=auth.organization_id,
        actor_user_id=auth.user_id,
        action="organization.member_added",
        resource_type="membership",
        metadata={"role": payload.role},
    )
    db.commit()
    db.refresh(mem)
    return MemberOut(
        id=mem.id,
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=mem.role,
        is_active=mem.is_active,
        created_at=mem.created_at,
    )


@router.get("/audit-events", response_model=list[AuditEventOut])
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=100),
    auth: AuthContext = Depends(require_permission(Permission.AUDIT_READ)),
    db: Session = Depends(get_db),
) -> list[AuditEventOut]:
    events = AuditRepository(db).list_recent(auth.organization_id, limit=limit)
    return [AuditEventOut.model_validate(e) for e in events]
