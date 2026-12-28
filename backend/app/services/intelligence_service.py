"""Intelligence orchestration service connecting Backend ORM models to the PyTorch InferenceEngine."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from kombu.exceptions import OperationalError as KombuOperationalError
from redis.exceptions import RedisError
from sqlalchemy import select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ConflictError, NotFoundError, ServiceUnavailableError, ValidationAppError
from backend.app.core.logging import get_logger
from backend.app.core.telemetry import (
    ML_INFERENCE_BATCH_SIZE,
    ML_INFERENCE_LATENCY_SECONDS,
    ML_INFERENCE_REQUESTS_TOTAL,
    ML_PREDICTION_SCORE,
)
from backend.app.models import (
    Candidate,
    IdempotencyKey,
    InferenceLog,
    Job,
    MatchingRequest,
    MatchingResult,
    RankingResult,
    Recommendation,
)
from backend.app.repositories.talent import CandidateRepository, JobRepository, MatchingRepository
from ml.datasets.taxonomy import get_taxonomy
from ml.features.education import DEFAULT_DEGREE, highest_degree, normalize_degree
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.inference.errors import ModelVersionNotFoundError
from ml.preprocessing.skill_extractor import (
    extract_candidate_skills_from_sections,
    normalize_skill_list,
    parse_job_description,
)

logger = get_logger(__name__)


def orm_candidate_to_payload(cand: Candidate) -> CandidatePayload:
    edu_level = DEFAULT_DEGREE
    if cand.education:
        edu_level = highest_degree(edu.degree for edu in cand.education)
    elif isinstance(cand.parsed_metadata_json, dict) and cand.parsed_metadata_json.get("detected_education"):
        edu_level = normalize_degree(str(cand.parsed_metadata_json["detected_education"]))

    taxonomy = get_taxonomy()
    extracted = extract_candidate_skills_from_sections(
        explicit_skills=[sk.normalized_name or sk.raw_name for sk in cand.skills],
        summary=cand.summary or "",
        raw_resume_text=cand.raw_resume_text or "",
        experience_texts=[f"{exp.title} {exp.description}" for exp in cand.experiences],
        taxonomy=taxonomy,
    )

    return CandidatePayload(
        candidate_id=str(cand.id),
        current_role=cand.current_role or cand.headline or "",
        skills=[sk.canonical_name for sk in extracted],
        years_experience=float(cand.years_experience),
        education_level=edu_level,
        summary=cand.summary or "",
        certifications=list(cand.certifications_json or []),
        job_history=[exp.title for exp in cand.experiences],
    )


def orm_job_to_payload(job: Job) -> JobPayload:
    taxonomy = get_taxonomy()
    raw_req = [r.normalized_skill or r.raw_skill for r in job.requirements if r.requirement_type == "required"]
    raw_pref = [r.normalized_skill or r.raw_skill for r in job.requirements if r.requirement_type == "preferred"]

    req = normalize_skill_list(raw_req, taxonomy)
    req_set = set(req)
    pref = [s for s in normalize_skill_list(raw_pref, taxonomy) if s not in req_set]

    # Backward-compatible recovery for jobs with empty/unparsed requirements but descriptive JD text
    if not req and not pref and (job.description or job.responsibilities):
        parsed_jd = parse_job_description(job.description or "", job.responsibilities or "", taxonomy)
        req = [sk.canonical_name for sk in parsed_jd.required_skills]
        pref = [sk.canonical_name for sk in parsed_jd.preferred_skills]

    return JobPayload(
        job_id=str(job.id),
        title=job.title,
        required_skills=req,
        preferred_skills=pref,
        min_experience_years=float(job.min_experience_years),
        education_requirement=normalize_degree(job.education_requirement),
        description=job.description or "",
        responsibilities=job.responsibilities or "",
    )


@contextmanager
def _inference_errors(model_name: str) -> Iterator[None]:
    """Translate inference failures into client-safe API errors, keeping detail in the logs."""
    try:
        yield
    except ModelVersionNotFoundError as exc:
        raise NotFoundError("The requested model version is not registered.") from exc
    except (TimeoutError, RuntimeError, ValueError) as exc:
        ML_INFERENCE_REQUESTS_TOTAL.labels(
            model_name=model_name, model_version="unknown", status="error"
        ).inc()
        logger.exception("Inference call failed", extra={"extra_data": {"model_name": model_name}})
        if isinstance(exc, TimeoutError):
            raise ServiceUnavailableError("Model inference timed out. Please retry.") from exc
        raise ServiceUnavailableError("Model inference is temporarily unavailable.") from exc


class IntelligenceService:
    """Orchestrates semantic matching, candidate ranking, skill gaps, career paths, and idempotency."""

    def __init__(self, db: Session, settings: Settings, engine: InferenceEngine) -> None:
        self.db = db
        self.settings = settings
        self.engine = engine
        self.cand_repo = CandidateRepository(db)
        self.job_repo = JobRepository(db)
        self.match_repo = MatchingRepository(db)

    def reserve_idempotency(
        self,
        organization_id: uuid.UUID,
        key: str | None,
        endpoint: str,
        payload_dict: dict[str, Any],
    ) -> tuple[uuid.UUID | None, dict[str, Any] | None]:
        """Atomically reserve an Idempotency-Key in PostgreSQL/SQLite (F-05).

        Returns `(reservation_id, None)` when the caller owns execution, or
        `(None, cached_response_body)` when an identical prior request already completed.
        Raises `409 ConflictError` on payload mismatch or concurrent in-flight duplicate.
        """
        if not key:
            return None, None
        req_hash = hashlib.sha256(
            json.dumps(payload_dict, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        row = IdempotencyKey(
            organization_id=organization_id,
            key=key,
            endpoint=endpoint,
            request_hash=req_hash,
            status="processing",
            response_status=0,
            response_body_json={},
        )
        try:
            with self.db.begin_nested():
                self.db.add(row)
                self.db.flush()
            self.db.commit()
            return row.id, None
        except IntegrityError:
            existing = self.db.scalar(
                select(IdempotencyKey).where(
                    IdempotencyKey.organization_id == organization_id,
                    IdempotencyKey.key == key,
                    IdempotencyKey.endpoint == endpoint,
                )
            )
            if existing is None:
                raise ConflictError("Concurrent idempotency conflict. Please retry.") from None
            if existing.request_hash != req_hash:
                raise ConflictError("Idempotency-Key reused with a different request payload.") from None
            if existing.status == "completed":
                return None, existing.response_body_json
            started = existing.created_at
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            now = datetime.now(UTC)
            # A process killed mid-request leaves "processing" behind forever. The lease is far
            # longer than any bounded request, so an expired one has no live owner.
            lease = timedelta(seconds=self.settings.idempotency_stale_processing_seconds)
            abandoned = existing.status == "processing" and now - started > lease
            if existing.status == "failed" or abandoned:
                # Conditional on the observed state so only one retry wins the reservation
                reclaimed = cast(
                    CursorResult[Any],
                    self.db.execute(
                        update(IdempotencyKey)
                        .where(
                            IdempotencyKey.id == existing.id,
                            IdempotencyKey.status == existing.status,
                            IdempotencyKey.created_at == existing.created_at,
                        )
                        .values(status="processing", response_status=0, created_at=now)
                        .execution_options(synchronize_session=False)
                    ),
                )
                self.db.commit()
                if (reclaimed.rowcount or 0) == 1:
                    return existing.id, None
            raise ConflictError(
                "A request with this Idempotency-Key is already in progress."
            ) from None

    def complete_idempotency(
        self,
        reservation_id: uuid.UUID | None,
        status_code: int,
        response_body: dict[str, Any],
    ) -> None:
        """Record the response and commit it together with the caller's pending writes.

        Callers run the operation with `commit=False`, so results and the completed key become
        durable atomically: a crash can no longer persist results that a retry then duplicates.
        """
        if reservation_id is not None:
            self.db.execute(
                update(IdempotencyKey)
                .where(IdempotencyKey.id == reservation_id)
                .values(
                    status="completed",
                    response_status=status_code,
                    response_body_json=response_body,
                )
            )
        self.db.commit()

    def fail_idempotency(
        self, reservation_id: uuid.UUID | None, *, include_completed: bool = False
    ) -> None:
        self.db.rollback()
        if reservation_id is None:
            return
        states = ("processing", "completed") if include_completed else ("processing",)
        self.db.execute(
            update(IdempotencyKey)
            .where(IdempotencyKey.id == reservation_id, IdempotencyKey.status.in_(states))
            .values(status="failed", response_status=500, response_body_json={})
        )
        self.db.commit()

    def _log_inference(
        self,
        *,
        organization_id: uuid.UUID,
        model_name: str,
        model_version: str,
        task_type: str,
        batch_size: int,
        latency_ms: float,
        device: str,
        scores: list[float],
        status: str = "success",
    ) -> None:
        ML_INFERENCE_REQUESTS_TOTAL.labels(
            model_name=model_name, model_version=model_version, status=status
        ).inc()
        ML_INFERENCE_LATENCY_SECONDS.labels(
            model_name=model_name, model_version=model_version
        ).observe(latency_ms / 1000.0)
        ML_INFERENCE_BATCH_SIZE.labels(model_name=model_name).observe(batch_size)
        for s in scores:
            ML_PREDICTION_SCORE.labels(model_name=model_name, model_version=model_version).observe(s)

        summary = {
            "count": len(scores),
            "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            "min_score": round(min(scores), 4) if scores else None,
            "max_score": round(max(scores), 4) if scores else None,
            "scores": [round(float(x), 4) for x in scores[:50]],
        }
        self.db.add(
            InferenceLog(
                organization_id=organization_id,
                model_name=model_name,
                model_version=model_version,
                task_type=task_type,
                batch_size=batch_size,
                latency_ms=latency_ms,
                device=device,
                status=status,
                prediction_summary_json=summary,
            )
        )

    def score_single_match(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        *,
        candidate_id: uuid.UUID,
        job_id: uuid.UUID,
        model_version: str | None = None,
        commit: bool = True,
    ) -> MatchingResult:
        cand = self.cand_repo.get_by_id(organization_id, candidate_id)
        if cand is None:
            raise NotFoundError("Candidate not found.")
        job = self.job_repo.get_by_id(organization_id, job_id)
        if job is None:
            raise NotFoundError("Job not found.")

        with _inference_errors("matching"):
            out = self.engine.score_match(
                orm_candidate_to_payload(cand),
                orm_job_to_payload(job),
                model_version=model_version,
            )

        req_row = MatchingRequest(
            organization_id=organization_id,
            requested_by=actor_user_id,
            job_id=job.id,
            model_version=out["model_version"],
            request_type="single",
            status="completed",
            candidate_count=1,
        )
        self.db.add(req_row)
        self.db.flush()

        res_row = MatchingResult(
            organization_id=organization_id,
            matching_request_id=req_row.id,
            candidate_id=cand.id,
            job_id=job.id,
            model_version=out["model_version"],
            similarity_score=out["similarity_score"],
            calibrated_confidence=out["calibrated_confidence"],
            calibration_target=out["calibration_target"],
            explanation_json=out["explanation"],
            latency_ms=out["latency_ms"],
        )
        self.db.add(res_row)
        self._log_inference(
            organization_id=organization_id,
            model_name="matching",
            model_version=out["model_version"],
            task_type="single_match",
            batch_size=1,
            latency_ms=out["latency_ms"],
            device=str(self.engine.device),
            scores=[out["calibrated_confidence"]],
        )
        self._flush_or_commit(commit)
        return res_row

    def _flush_or_commit(self, commit: bool) -> None:
        if commit:
            self.db.commit()
        else:
            self.db.flush()

    def batch_match(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        *,
        job_id: uuid.UUID,
        candidate_ids: list[uuid.UUID],
        model_version: str | None = None,
        async_execution: bool = False,
        commit: bool = True,
        reservation_id: uuid.UUID | None = None,
        serialize: Callable[[MatchingRequest], dict[str, Any]] | None = None,
    ) -> MatchingRequest:
        """Match a batch synchronously, or enqueue it.

        For async execution the request row and the idempotent response are committed *before*
        the task is published, so a crash in between cannot enqueue the same batch twice.
        """
        if len(candidate_ids) > self.settings.max_batch_match_items:
            raise ValidationAppError(
                f"Batch size exceeds maximum limit of {self.settings.max_batch_match_items}."
            )
        job = self.job_repo.get_by_id(organization_id, job_id)
        if job is None:
            raise NotFoundError("Job not found.")
        cands = self.cand_repo.get_many_by_ids(organization_id, candidate_ids, max_items=self.settings.max_batch_match_items)
        if not cands:
            raise NotFoundError("No matching candidates found for this organization.")

        if async_execution:
            from backend.app.workers.celery_app import celery_app
            from backend.app.workers.tasks import run_batch_matching_task

            req_row = MatchingRequest(
                organization_id=organization_id,
                requested_by=actor_user_id,
                job_id=job.id,
                model_version=model_version or "active",
                request_type="batch",
                status="pending",
                candidate_count=len(cands),
                task_id=str(uuid.uuid4()),
            )
            self.db.add(req_row)
            self.db.flush()
            if reservation_id is not None and serialize is not None:
                self.complete_idempotency(reservation_id, 200, serialize(req_row))
            else:
                self.db.commit()

            # Bounded fail-fast broker publish (F-06): never hang indefinitely on Redis outage
            task_args = [
                str(req_row.id),
                str(organization_id),
                str(job.id),
                [str(c.id) for c in cands],
                model_version,
            ]
            try:
                if celery_app.conf.task_always_eager:
                    run_batch_matching_task.apply_async(
                        args=task_args, task_id=req_row.task_id, retry=False
                    )
                else:
                    with celery_app.connection_for_write(
                        url=celery_app.conf.broker_url,
                        connect_timeout=float(self.settings.celery_broker_connect_timeout_seconds),
                    ) as conn:
                        conn.ensure_connection(max_retries=0)
                        run_batch_matching_task.apply_async(
                            args=task_args,
                            task_id=req_row.task_id,
                            connection=conn,
                            retry=False,
                        )
            except (KombuOperationalError, RedisError, TimeoutError, OSError) as exc:
                req_row.status = "failed"
                req_row.error_message = "Background task broker temporarily unavailable."
                self.db.commit()
                # Nothing was enqueued: let the same Idempotency-Key be retried
                self.fail_idempotency(reservation_id, include_completed=True)
                raise ServiceUnavailableError(
                    "Background task queue is temporarily unavailable. Please retry later."
                ) from exc

            self.db.expire_all()
            loaded = self.match_repo.get_request(organization_id, req_row.id)
            assert loaded is not None
            return loaded

        with _inference_errors("matching"):
            batch_out = self.engine.batch_match(
                [orm_candidate_to_payload(c) for c in cands],
                orm_job_to_payload(job),
                model_version=model_version,
            )

        req_row = MatchingRequest(
            organization_id=organization_id,
            requested_by=actor_user_id,
            job_id=job.id,
            model_version=batch_out["model_version"],
            request_type="batch",
            status="completed",
            candidate_count=len(cands),
        )
        self.db.add(req_row)
        self.db.flush()

        scores: list[float] = []
        for item in batch_out["results"]:
            scores.append(item["calibrated_confidence"])
            self.db.add(
                MatchingResult(
                    organization_id=organization_id,
                    matching_request_id=req_row.id,
                    candidate_id=uuid.UUID(item["candidate_id"]),
                    job_id=job.id,
                    model_version=item["model_version"],
                    similarity_score=item["similarity_score"],
                    calibrated_confidence=item["calibrated_confidence"],
                    calibration_target=item["calibration_target"],
                    explanation_json=item["explanation"],
                    latency_ms=item["latency_ms"],
                )
            )
        self._log_inference(
            organization_id=organization_id,
            model_name="matching",
            model_version=batch_out["model_version"],
            task_type="batch_match",
            batch_size=len(cands),
            latency_ms=batch_out["total_latency_ms"],
            device=batch_out["device"],
            scores=scores,
        )
        self._flush_or_commit(commit)
        loaded = self.match_repo.get_request(organization_id, req_row.id)
        assert loaded is not None
        return loaded

    def rank_for_job(
        self,
        organization_id: uuid.UUID,
        *,
        job_id: uuid.UUID,
        candidate_ids: list[uuid.UUID] | None = None,
        limit: int = 25,
        matching_version: str | None = None,
        ranking_version: str | None = None,
    ) -> dict[str, Any]:
        job = self.job_repo.get_by_id(organization_id, job_id)
        if job is None:
            raise NotFoundError("Job not found.")
        # `limit` bounds the *output*. It used to cut the candidate pool before scoring, so the
        # best candidate could be dropped unseen merely for not being among the newest `limit`.
        pool_cap = self.settings.max_ranking_candidates
        bounded_limit = max(1, min(limit, pool_cap))
        if candidate_ids:
            cands = self.cand_repo.get_many_by_ids(organization_id, candidate_ids, max_items=pool_cap)
            eligible_total = len(set(candidate_ids))
        else:
            cands, eligible_total = self.cand_repo.list_paginated(
                organization_id, limit=pool_cap, offset=0, exclude_anonymized=True
            )

        if not cands:
            return {
                "job_id": job.id,
                "job_title": job.title,
                "model_version": ranking_version or "none",
                "matching_model_version": matching_version or "none",
                "ranking_mode": "listwise",
                "latency_ms": 0.0,
                "candidates_scored": 0,
                "candidates_eligible": eligible_total,
                "ranked_candidates": [],
            }

        with _inference_errors("ranking"):
            rank_out = self.engine.rank_candidates(
                [orm_candidate_to_payload(c) for c in cands],
                orm_job_to_payload(job),
                matching_version=matching_version,
                ranking_version=ranking_version,
            )

        cand_by_id = {str(c.id): c for c in cands}
        enriched: list[dict[str, Any]] = []
        scores: list[float] = []
        for item in rank_out["ranked_candidates"][:bounded_limit]:
            c_orm = cand_by_id[item["candidate_id"]]
            scores.append(item["calibrated_confidence"])
            self.db.add(
                RankingResult(
                    organization_id=organization_id,
                    job_id=job.id,
                    candidate_id=c_orm.id,
                    model_version=rank_out["model_version"],
                    ranking_mode=rank_out["ranking_mode"],
                    rank_position=item["rank_position"],
                    ranking_score=item["ranking_score"],
                    feature_contributions_json=item["feature_contributions"],
                )
            )
            enriched.append(
                {
                    "rank_position": item["rank_position"],
                    "candidate_id": c_orm.id,
                    "candidate_name": c_orm.full_name,
                    "current_role": c_orm.current_role,
                    "ranking_score": item["ranking_score"],
                    "similarity_score": item["similarity_score"],
                    "calibrated_confidence": item["calibrated_confidence"],
                    "feature_contributions": item["feature_contributions"],
                    "explanation": item["explanation"],
                }
            )

        self._log_inference(
            organization_id=organization_id,
            model_name="ranking",
            model_version=rank_out["model_version"],
            task_type="rank_candidates",
            batch_size=len(cands),
            latency_ms=rank_out["latency_ms"],
            device=rank_out["device"],
            scores=scores,
        )
        self.db.commit()

        return {
            "job_id": job.id,
            "job_title": job.title,
            "model_version": rank_out["model_version"],
            "matching_model_version": rank_out["matching_model_version"],
            "ranking_mode": rank_out["ranking_mode"],
            "latency_ms": rank_out["latency_ms"],
            "candidates_scored": len(cands),
            "candidates_eligible": eligible_total,
            "ranked_candidates": enriched,
        }

    def analyze_skill_gaps(
        self,
        organization_id: uuid.UUID,
        *,
        candidate_id: uuid.UUID,
        job_id: uuid.UUID,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        cand = self.cand_repo.get_by_id(organization_id, candidate_id)
        if cand is None:
            raise NotFoundError("Candidate not found.")
        job = self.job_repo.get_by_id(organization_id, job_id)
        if job is None:
            raise NotFoundError("Job not found.")

        with _inference_errors("skill_gap"):
            out = self.engine.analyze_skill_gaps(
                orm_candidate_to_payload(cand),
                orm_job_to_payload(job),
                model_version=model_version,
            )

        rec = Recommendation(
            organization_id=organization_id,
            candidate_id=cand.id,
            job_id=job.id,
            recommendation_type="skill_gap",
            model_version=out["model_version"],
            payload_json=out,
        )
        self.db.add(rec)
        self._log_inference(
            organization_id=organization_id,
            model_name="skill_gap",
            model_version=out["model_version"],
            task_type="skill_gap",
            batch_size=1,
            latency_ms=out["latency_ms"],
            device=str(self.engine.device),
            scores=[out["required_skill_coverage"]],
        )
        self.db.commit()
        self.db.refresh(rec)
        return {**out, "recommendation_id": rec.id, "candidate_id": cand.id, "job_id": job.id}

    def recommend_career_path(
        self,
        organization_id: uuid.UUID,
        *,
        candidate_id: uuid.UUID,
        top_k: int = 5,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        cand = self.cand_repo.get_by_id(organization_id, candidate_id)
        if cand is None:
            raise NotFoundError("Candidate not found.")

        with _inference_errors("career_path"):
            out = self.engine.recommend_career_paths(
                orm_candidate_to_payload(cand),
                top_k=top_k,
                model_version=model_version,
            )

        rec = Recommendation(
            organization_id=organization_id,
            candidate_id=cand.id,
            job_id=None,
            recommendation_type="career_path",
            model_version=out["model_version"],
            payload_json=out,
        )
        self.db.add(rec)
        top_scores = [r["recommendation_score"] for r in out["recommendations"]]
        self._log_inference(
            organization_id=organization_id,
            model_name="career_path",
            model_version=out["model_version"],
            task_type="career_path",
            batch_size=1,
            latency_ms=out["latency_ms"],
            device=str(self.engine.device),
            scores=top_scores[:1],
        )
        self.db.commit()
        self.db.refresh(rec)
        return {**out, "recommendation_id": rec.id, "candidate_id": cand.id}
