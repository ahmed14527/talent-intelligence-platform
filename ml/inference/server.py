"""Independently deployable, service-authenticated HTTP Inference Service (F-10).

All `/v1/*` inference endpoints require a short-lived signed service JWT issued by
the Backend API (`iss=tip-backend`, `aud=tip-ml-inference`, `scope=ml:infer`).

Run standalone:
    uvicorn ml.inference.server:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from backend.app.core.service_auth import (
    SERVICE_TOKEN_SCOPE_INFER,
    ServiceAuthError,
    verify_inference_service_token,
)
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload

_engine: InferenceEngine | None = None
_engine_is_override: bool = False
_service_secret_override: str | None = None
_bearer = HTTPBearer(auto_error=False)


def set_inference_engine_override(engine: InferenceEngine | None) -> None:
    global _engine, _engine_is_override
    _engine = engine
    _engine_is_override = engine is not None


def set_service_secret_override(secret: str | None) -> None:
    global _service_secret_override
    _service_secret_override = secret


def _get_service_secret() -> str:
    if _service_secret_override is not None:
        return _service_secret_override
    secret = os.getenv(
        "INFERENCE_SERVICE_SECRET",
        "dev-only-inference-service-secret-replace-in-prod-000000",
    )
    app_env = os.getenv("APP_ENV", "development").lower()
    if app_env == "production" and ("dev-only" in secret.lower() or len(secret) < 32):
        raise RuntimeError("INFERENCE_SERVICE_SECRET must be explicitly configured in production.")
    return secret


def require_service_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Missing service authorization bearer token.")
    try:
        return verify_inference_service_token(
            credentials.credentials,
            secret=_get_service_secret(),
            required_scope=SERVICE_TOKEN_SCOPE_INFER,
        )
    except ServiceAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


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
    global _engine
    _get_service_secret()
    get_inference_engine()
    yield
    if _engine is not None and not _engine_is_override:
        _engine.shutdown()
        _engine = None


app = FastAPI(
    title="Talent Intelligence ML Inference Service",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


class CandidateIn(BaseModel):
    candidate_id: str = Field(..., max_length=128)
    current_role: str = Field(default="", max_length=256)
    skills: list[str] = Field(default_factory=list, max_length=100)
    years_experience: float = Field(default=0.0, ge=0.0, le=60.0)
    education_level: str = Field(default="bachelors", max_length=64)
    summary: str = Field(default="", max_length=8000)
    certifications: list[str] = Field(default_factory=list, max_length=50)
    job_history: list[str] = Field(default_factory=list, max_length=50)
    current_role_category: str = Field(default="", max_length=128)


class JobIn(BaseModel):
    job_id: str = Field(..., max_length=128)
    title: str = Field(..., max_length=256)
    required_skills: list[str] = Field(default_factory=list, max_length=100)
    preferred_skills: list[str] = Field(default_factory=list, max_length=100)
    min_experience_years: float = Field(default=0.0, ge=0.0, le=40.0)
    education_requirement: str = Field(default="bachelors", max_length=64)
    description: str = Field(default="", max_length=12000)
    responsibilities: str = Field(default="", max_length=12000)
    role_category: str = Field(default="", max_length=128)


class BatchMatchRequest(BaseModel):
    candidates: list[CandidateIn] = Field(..., max_length=64)
    job: JobIn
    model_version: str | None = Field(default=None, max_length=64)
    matching_version: str | None = Field(default=None, max_length=64)


class CareerPathRequest(BaseModel):
    candidate: CandidateIn
    top_k: int = Field(default=5, ge=1, le=14)
    model_version: str | None = Field(default=None, max_length=64)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "ml-inference"}


@app.get("/ready")
def ready() -> dict[str, Any]:
    h = get_inference_engine().health()
    if not h["ready"]:
        raise HTTPException(status_code=503, detail="Matching model not loaded.")
    return {
        "ready": True,
        "device": h.get("device"),
        "loaded_models_count": len(h.get("loaded_models", {})),
    }


@app.post("/v1/match/batch")
def match_batch(
    req: BatchMatchRequest,
    _svc: dict[str, Any] = Depends(require_service_auth),
) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.batch_match(
        [CandidatePayload(**c.model_dump()) for c in req.candidates],
        JobPayload(**req.job.model_dump()),
        model_version=req.model_version,
    )


@app.post("/v1/rank")
def rank(
    req: BatchMatchRequest,
    _svc: dict[str, Any] = Depends(require_service_auth),
) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.rank_candidates(
        [CandidatePayload(**c.model_dump()) for c in req.candidates],
        JobPayload(**req.job.model_dump()),
        matching_version=req.matching_version,
        ranking_version=req.model_version,
    )


@app.post("/v1/skill-gaps")
def skill_gaps(
    req: BatchMatchRequest,
    _svc: dict[str, Any] = Depends(require_service_auth),
) -> dict[str, Any]:
    if not req.candidates:
        raise HTTPException(status_code=422, detail="At least one candidate is required.")
    eng = get_inference_engine()
    return eng.analyze_skill_gaps(
        CandidatePayload(**req.candidates[0].model_dump()),
        JobPayload(**req.job.model_dump()),
        model_version=req.model_version,
    )


@app.post("/v1/career-path")
def career_path(
    req: CareerPathRequest,
    _svc: dict[str, Any] = Depends(require_service_auth),
) -> dict[str, Any]:
    eng = get_inference_engine()
    return eng.recommend_career_paths(
        CandidatePayload(**req.candidate.model_dump()),
        top_k=req.top_k,
        model_version=req.model_version,
    )
