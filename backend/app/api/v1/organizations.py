"""Organization settings, RBAC membership, invitations, ownership transfer, audit log, and overview."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    AuthContext,
    get_client_ip,
    get_current_auth,
    get_inference_engine,
    require_permission,
)
from backend.app.core.config import Settings, get_settings
from backend.app.core.security import Permission
from backend.app.database.session import get_db
from backend.app.repositories.talent import AuditRepository, OrganizationRepository
from backend.app.schemas.auth import TokenPairResponse
from backend.app.schemas.common import (
    AuditEventOut,
    InvitationAcceptRequest,
    InvitationCreatedResponse,
    InvitationCreateRequest,
    InvitationOut,
    InvitationRegisterAcceptRequest,
    MemberInviteRequest,
    MemberOut,
    MemberRoleUpdateRequest,
    MessageResponse,
    OrganizationOut,
    OrganizationUpdate,
    OwnershipTransferRequest,
    OwnershipTransferResponse,
)
from backend.app.schemas.ml import DashboardOverviewResponse
from backend.app.services.organization_service import OrganizationService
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
    settings: Settings = Depends(get_settings),
) -> OrganizationOut:
    org = OrganizationService(db, settings).get_current(auth.organization_id)
    return OrganizationOut.model_validate(org)


@router.patch("/current", response_model=OrganizationOut)
def update_current_organization(
    payload: OrganizationUpdate,
    auth: AuthContext = Depends(require_permission(Permission.ORG_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> OrganizationOut:
    org = OrganizationService(db, settings).update_current(auth, payload)
    return OrganizationOut.model_validate(org)


@router.get("/members", response_model=list[MemberOut])
def list_members(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[MemberOut]:
    return OrganizationService(db, settings).list_members(auth)


@router.post("/members", response_model=MemberOut, status_code=status.HTTP_201_CREATED)
def add_member_disabled(
    payload: MemberInviteRequest,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MemberOut:
    """Legacy direct member creation disabled (F-02); use /organizations/invitations."""
    OrganizationService(db, settings).reject_direct_member_creation(auth, payload.role)
    raise AssertionError("unreachable")


@router.patch("/members/{membership_id}/role", response_model=MemberOut)
def update_member_role(
    membership_id: uuid.UUID,
    payload: MemberRoleUpdateRequest,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MemberOut:
    return OrganizationService(db, settings).update_member_role(auth, membership_id, payload)


@router.delete("/members/{membership_id}", response_model=MessageResponse)
def remove_member(
    membership_id: uuid.UUID,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MessageResponse:
    OrganizationService(db, settings).remove_member(auth, membership_id)
    return MessageResponse(message="Organization member removed.")


@router.post(
    "/invitations",
    response_model=InvitationCreatedResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_invitation(
    payload: InvitationCreateRequest,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> InvitationCreatedResponse:
    return OrganizationService(db, settings).create_invitation(auth, payload)


@router.get("/invitations", response_model=list[InvitationOut])
def list_invitations(
    limit: int = Query(default=50, ge=1, le=100),
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[InvitationOut]:
    return OrganizationService(db, settings).list_invitations(auth, limit=limit)


@router.delete("/invitations/{invitation_id}", response_model=InvitationOut)
def revoke_invitation(
    invitation_id: uuid.UUID,
    auth: AuthContext = Depends(require_permission(Permission.MEMBERS_MANAGE)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> InvitationOut:
    return OrganizationService(db, settings).revoke_invitation(auth, invitation_id)


@router.post("/invitations/accept", response_model=MemberOut)
def accept_invitation(
    payload: InvitationAcceptRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MemberOut:
    return OrganizationService(db, settings).accept_invitation_authenticated(auth, payload)


@router.post(
    "/invitations/register",
    response_model=TokenPairResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_and_accept_invitation(
    payload: InvitationRegisterAcceptRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenPairResponse:
    ip = get_client_ip(request)
    return OrganizationService(db, settings).register_and_accept_invitation(payload, ip_address=ip)


@router.post("/ownership/transfer", response_model=OwnershipTransferResponse)
def transfer_ownership(
    payload: OwnershipTransferRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> OwnershipTransferResponse:
    return OrganizationService(db, settings).transfer_ownership(auth, payload)


@router.get("/audit-events", response_model=list[AuditEventOut])
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=100),
    auth: AuthContext = Depends(require_permission(Permission.AUDIT_READ)),
    db: Session = Depends(get_db),
) -> list[AuditEventOut]:
    events = AuditRepository(db).list_recent(auth.organization_id, limit=limit)
    return [AuditEventOut.model_validate(e) for e in events]
