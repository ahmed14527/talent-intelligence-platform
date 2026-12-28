"""Matching, Ranking, Recommendations, and MLOps API schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

# Bounded like the inference server's own limit, so a long value is a 422 in every mode
ModelVersionRef = Annotated[str | None, Field(max_length=64)]


class MatchScoreRequest(BaseModel):
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: ModelVersionRef = None


class BatchMatchRequest(BaseModel):
    job_id: uuid.UUID
    candidate_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=50)
    model_version: ModelVersionRef = None
    async_execution: bool = False


class MatchResultOut(BaseModel):
    id: uuid.UUID
    matching_request_id: uuid.UUID
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: str
    similarity_score: float
    calibrated_confidence: float
    calibration_target: str
    explanation: dict[str, Any]
    latency_ms: float
    created_at: datetime


class MatchingRequestOut(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    model_version: str
    request_type: str
    status: str
    task_id: str | None
    candidate_count: int
    error_message: str | None
    results: list[MatchResultOut]
    created_at: datetime


class RankCandidatesRequest(BaseModel):
    candidate_ids: list[uuid.UUID] | None = Field(default=None, max_length=100)
    limit: int = Field(default=25, ge=1, le=100)
    matching_model_version: ModelVersionRef = None
    ranking_model_version: ModelVersionRef = None


class RankedCandidateOut(BaseModel):
    rank_position: int
    candidate_id: uuid.UUID
    candidate_name: str
    current_role: str | None
    ranking_score: float
    similarity_score: float
    calibrated_confidence: float
    feature_contributions: dict[str, float]
    explanation: dict[str, Any]


class RankingResponse(BaseModel):
    job_id: uuid.UUID
    job_title: str
    model_version: str
    matching_model_version: str
    ranking_mode: str
    latency_ms: float
    # Ranking covers at most MAX_RANKING_CANDIDATES profiles; when fewer were scored than are
    # eligible the list is not the best of the whole organization, and the UI says so.
    candidates_scored: int = 0
    candidates_eligible: int = 0
    ranked_candidates: list[RankedCandidateOut]


class SkillGapRequest(BaseModel):
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: ModelVersionRef = None


class SkillGapResponse(BaseModel):
    recommendation_id: uuid.UUID
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: str
    required_skill_coverage: float
    matched_skills: list[dict[str, Any]]
    missing_required_skills: list[dict[str, Any]]
    missing_preferred_skills: list[dict[str, Any]]
    taxonomy_source: str
    latency_ms: float


class CareerPathRequest(BaseModel):
    candidate_id: uuid.UUID
    top_k: int = Field(default=5, ge=1, le=10)
    model_version: ModelVersionRef = None


class CareerPathResponse(BaseModel):
    recommendation_id: uuid.UUID
    candidate_id: uuid.UUID
    current_role_category: str
    model_version: str
    recommendations: list[dict[str, Any]]
    disclaimer: str
    latency_ms: float


class ModelPromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(..., pattern="^(matching|ranking|skill_gap|career_path)$")
    version: str = Field(..., min_length=1, max_length=64)


class DashboardOverviewResponse(BaseModel):
    organization_name: str
    candidates_count: int
    jobs_count: int
    open_jobs_count: int
    matching_runs_count: int
    avg_calibrated_confidence: float | None
    active_models_count: int
    recent_matches: list[dict[str, Any]]
    data_origins_present: list[str]
