"""Independently deployable HTTP Inference Service (FastAPI) wrapping InferenceEngine.

Run standalone:
    uvicorn ml.inference.server:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload

_engine: InferenceEngine | None = None


def get_inference_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine(
            registry_dir=os.getenv("MODEL_REGISTRY_DIR", "./models_store"),
            device=os.getenv("INFERENCE_DEVICE", "auto"),
            max_batch_size=int(os.getenv("INFERENCE_MAX_BATCH_SIZE", "32")),
            timeout_seconds=float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "15")),
        )
        _engine.load_all_available()
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_inference_engine()
    yield
    if _engine is not None:
        _engine.shutdown()


app = FastAPI(title="Talent Intelligence ML Inference Service", version="1.0.0", lifespan=lifespan)


class CandidateIn(BaseModel):
    candidate_id: str
    current_role: str = ""
    skills: list[str] = Field(default_factory=list)
    years_experience: float = 0.0
    education_level: str = "bachelors"
    summary: str = ""
    certifications: list[str] = Field(default_factory=list)
    job_history: list[str] = Field(default_factory=list)
    current_role_category: str = ""


class JobIn(BaseModel):
    job_id: str
    title: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience_years: float = 0.0
    education_requirement: str = "bachelors"
    description: str = ""
    responsibilities: str = ""
    role_category: str = ""


class BatchMatchRequest(BaseModel):
    candidates: list[CandidateIn] = Field(..., max_length=64)
    job: JobIn
    model_version: str | None = None


class CareerPathRequest(BaseModel):
    candidate: CandidateIn
    top_k: int = Field(default=5, ge=1, le=14)
    model_version: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return get_inference_engine().health()


@app.get("/ready")
def ready() -> dict[str, Any]:
    h = get_inference_engine().health()
    if not h["ready"]:
        raise HTTPException(status_code=503, detail="Matching model not loaded.")
    return h


@app.post("/v1/match/batch")
def match_batch(req: BatchMatchRequest) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.batch_match(
        [CandidatePayload(**c.model_dump()) for c in req.candidates],
        JobPayload(**req.job.model_dump()),
        model_version=req.model_version,
    )


@app.post("/v1/rank")
def rank(req: BatchMatchRequest) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.rank_candidates(
        [CandidatePayload(**c.model_dump()) for c in req.candidates],
        JobPayload(**req.job.model_dump()),
        ranking_version=req.model_version,
    )


@app.post("/v1/skill-gaps")
def skill_gaps(req: BatchMatchRequest) -> dict[str, Any]:
    if not req.candidates:
        raise HTTPException(status_code=422, detail="At least one candidate is required.")
    eng = get_inference_engine()
    return eng.analyze_skill_gaps(
        CandidatePayload(**req.candidates[0].model_dump()),
        JobPayload(**req.job.model_dump()),
        model_version=req.model_version,
    )


@app.post("/v1/career-path")
def career_path(req: CareerPathRequest) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.recommend_career_paths(
        CandidatePayload(**req.candidate.model_dump()),
        top_k=req.top_k,
        model_version=req.model_version,
    )
