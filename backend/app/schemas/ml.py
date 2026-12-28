"""Matching, Ranking, Recommendations, and MLOps API schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MatchScoreRequest(BaseModel):
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: str | None = None


class BatchMatchRequest(BaseModel):
    job_id: uuid.UUID
    candidate_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=50)
    model_version: str | None = None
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
    matching_model_version: str | None = None
    ranking_model_version: str | None = None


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
    ranked_candidates: list[RankedCandidateOut]


class SkillGapRequest(BaseModel):
    candidate_id: uuid.UUID
    job_id: uuid.UUID
    model_version: str | None = None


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
    model_version: str | None = None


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
