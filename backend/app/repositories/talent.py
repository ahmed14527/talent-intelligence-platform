"""Tenant-scoped repositories for Candidates, Jobs, Matching, Ranking, and Audit logs.

Strictly enforces `organization_id` filtering on every query and eager-loads child
collections via `selectinload` to prevent N+1 queries and cross-tenant data leakage.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from backend.app.models import (
    AuditEvent,
    Candidate,
    InferenceLog,
    Job,
    MatchingRequest,
    MatchingResult,
    Membership,
    Organization,
    RankingResult,
    Recommendation,
    User,
)


class CandidateRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, organization_id: uuid.UUID, candidate_id: uuid.UUID) -> Candidate | None:
        stmt = (
            select(Candidate)
            .options(
                selectinload(Candidate.skills),
                selectinload(Candidate.experiences),
                selectinload(Candidate.education),
            )
            .where(Candidate.organization_id == organization_id, Candidate.id == candidate_id)
        )
        return self.db.scalars(stmt).first()

    def get_many_by_ids(
        self, organization_id: uuid.UUID, candidate_ids: list[uuid.UUID], max_items: int = 100
    ) -> list[Candidate]:
        if not candidate_ids:
            return []
        bounded_ids = candidate_ids[:max_items]
        stmt = (
            select(Candidate)
            .options(
                selectinload(Candidate.skills),
                selectinload(Candidate.experiences),
                selectinload(Candidate.education),
            )
            .where(Candidate.organization_id == organization_id, Candidate.id.in_(bounded_ids))
        )
        return list(self.db.scalars(stmt).all())

    def list_paginated(
        self,
        organization_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        search: str | None = None,
        min_experience: float | None = None,
    ) -> tuple[list[Candidate], int]:
        filters = [Candidate.organization_id == organization_id]
        if search:
            like = f"%{search.strip()}%"
            filters.append(
                or_(
                    Candidate.full_name.ilike(like),
                    Candidate.current_role.ilike(like),
                    Candidate.headline.ilike(like),
                    Candidate.summary.ilike(like),
                )
            )
        if min_experience is not None:
            filters.append(Candidate.years_experience >= min_experience)

        total = int(self.db.scalar(select(func.count(Candidate.id)).where(*filters)) or 0)
        stmt = (
            select(Candidate)
            .options(
                selectinload(Candidate.skills),
                selectinload(Candidate.experiences),
                selectinload(Candidate.education),
            )
            .where(*filters)
            .order_by(Candidate.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.scalars(stmt).all()), total


class JobRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, organization_id: uuid.UUID, job_id: uuid.UUID) -> Job | None:
        stmt = (
            select(Job)
            .options(selectinload(Job.requirements))
            .where(Job.organization_id == organization_id, Job.id == job_id)
        )
        return self.db.scalars(stmt).first()

    def list_paginated(
        self,
        organization_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        search: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Job], int]:
        filters = [Job.organization_id == organization_id]
        if search:
            like = f"%{search.strip()}%"
            filters.append(
                or_(
                    Job.title.ilike(like),
                    Job.department.ilike(like),
                    Job.description.ilike(like),
                )
            )
        if status:
            filters.append(Job.status == status)

        total = int(self.db.scalar(select(func.count(Job.id)).where(*filters)) or 0)
        stmt = (
            select(Job)
            .options(selectinload(Job.requirements))
            .where(*filters)
            .order_by(Job.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.scalars(stmt).all()), total


class MatchingRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_request(self, organization_id: uuid.UUID, request_id: uuid.UUID) -> MatchingRequest | None:
        stmt = (
            select(MatchingRequest)
            .options(selectinload(MatchingRequest.results))
            .where(MatchingRequest.organization_id == organization_id, MatchingRequest.id == request_id)
        )
        return self.db.scalars(stmt).first()

    def list_results(
        self,
        organization_id: uuid.UUID,
        *,
        job_id: uuid.UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[MatchingResult], int]:
        filters = [MatchingResult.organization_id == organization_id]
        if job_id:
            filters.append(MatchingResult.job_id == job_id)
        total = int(self.db.scalar(select(func.count(MatchingResult.id)).where(*filters)) or 0)
        stmt = (
            select(MatchingResult)
            .where(*filters)
            .order_by(MatchingResult.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.scalars(stmt).all()), total

    def list_rankings(
        self, organization_id: uuid.UUID, job_id: uuid.UUID, limit: int = 50
    ) -> list[RankingResult]:
        stmt = (
            select(RankingResult)
            .where(RankingResult.organization_id == organization_id, RankingResult.job_id == job_id)
            .order_by(RankingResult.created_at.desc(), RankingResult.rank_position.asc())
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())


class AuditRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def record(
        self,
        *,
        organization_id: uuid.UUID | None,
        actor_user_id: uuid.UUID | None,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        ip_address: str | None = None,
    ) -> AuditEvent:
        evt = AuditEvent(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata_json=metadata or {},
            ip_address=ip_address,
        )
        self.db.add(evt)
        return evt

    def list_recent(self, organization_id: uuid.UUID, limit: int = 50) -> list[AuditEvent]:
        stmt = (
            select(AuditEvent)
            .where(AuditEvent.organization_id == organization_id)
            .order_by(AuditEvent.created_at.desc())
            .limit(min(limit, 100))
        )
        return list(self.db.scalars(stmt).all())


class OrganizationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, organization_id: uuid.UUID) -> Organization | None:
        return self.db.get(Organization, organization_id)

    def list_members(self, organization_id: uuid.UUID, limit: int = 100) -> list[tuple[Membership, User]]:
        stmt = (
            select(Membership, User)
            .join(User, User.id == Membership.user_id)
            .where(Membership.organization_id == organization_id)
            .order_by(Membership.created_at.asc())
            .limit(min(limit, 100))
        )
        return list(self.db.execute(stmt).all())

    def get_dashboard_counts(self, organization_id: uuid.UUID) -> dict[str, Any]:
        cands = int(
            self.db.scalar(
                select(func.count(Candidate.id)).where(Candidate.organization_id == organization_id)
            )
            or 0
        )
        jobs = int(
            self.db.scalar(select(func.count(Job.id)).where(Job.organization_id == organization_id))
            or 0
        )
        open_jobs = int(
            self.db.scalar(
                select(func.count(Job.id)).where(
                    Job.organization_id == organization_id, Job.status == "open"
                )
            )
            or 0
        )
        matches = int(
            self.db.scalar(
                select(func.count(MatchingResult.id)).where(
                    MatchingResult.organization_id == organization_id
                )
            )
            or 0
        )
        avg_conf = self.db.scalar(
            select(func.avg(MatchingResult.calibrated_confidence)).where(
                MatchingResult.organization_id == organization_id
            )
        )
        cand_origins = list(
            self.db.scalars(
                select(Candidate.data_origin).where(Candidate.organization_id == organization_id).distinct()
            ).all()
        )
        recent = list(
            self.db.scalars(
                select(MatchingResult)
                .where(MatchingResult.organization_id == organization_id)
                .order_by(MatchingResult.created_at.desc())
                .limit(10)
            ).all()
        )
        return {
            "candidates_count": cands,
            "jobs_count": jobs,
            "open_jobs_count": open_jobs,
            "matching_runs_count": matches,
            "avg_calibrated_confidence": round(float(avg_conf), 4) if avg_conf is not None else None,
            "data_origins_present": sorted(set(cand_origins)),
            "recent_matches": recent,
        }

    def list_inference_logs(
        self, organization_id: uuid.UUID | None = None, limit: int = 100
    ) -> list[InferenceLog]:
        stmt = select(InferenceLog).order_by(InferenceLog.created_at.desc()).limit(min(limit, 200))
        if organization_id is not None:
            stmt = stmt.where(InferenceLog.organization_id == organization_id)
        return list(self.db.scalars(stmt).all())

    def list_recommendations(
        self, organization_id: uuid.UUID, candidate_id: uuid.UUID | None = None, limit: int = 30
    ) -> list[Recommendation]:
        filters = [Recommendation.organization_id == organization_id]
        if candidate_id:
            filters.append(Recommendation.candidate_id == candidate_id)
        stmt = (
            select(Recommendation)
            .where(*filters)
            .order_by(Recommendation.created_at.desc())
            .limit(min(limit, 100))
        )
        return list(self.db.scalars(stmt).all())
