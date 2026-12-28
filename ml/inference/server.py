"""Independently deployable, service-authenticated HTTP Inference Service (F-10).

All `/v1/*` inference endpoints require a short-lived signed service JWT issued by
the Backend API (`iss=tip-backend`, `aud=tip-ml-inference`, `scope=ml:infer`).

Run standalone:
    uvicorn ml.inference.server:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import torch
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from backend.app.core.config import is_placeholder_secret
from backend.app.core.service_auth import (
    SERVICE_TOKEN_SCOPE_INFER,
    ServiceAuthError,
    verify_inference_service_token,
)
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.inference.errors import ModelVersionNotFoundError

SERVER_REQUESTS_TOTAL = Counter(
    "tip_inference_server_requests_total", "Inference requests handled", ["route", "status_code"]
)
SERVER_LATENCY_SECONDS = Histogram(
    "tip_inference_server_latency_seconds",
    "Inference request latency",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0),
)
MODELS_LOADED = Gauge("tip_inference_models_loaded", "Model versions currently loaded")
GPU_MEMORY_USED_BYTES = Gauge(
    "tip_ml_gpu_memory_used_bytes", "GPU memory allocated by the inference service (0 on CPU)"
)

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
    if app_env in ("staging", "production") and (is_placeholder_secret(secret) or len(secret) < 32):
        raise RuntimeError(f"INFERENCE_SERVICE_SECRET must be explicitly configured in {app_env}.")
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
    openapi_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def _record_metrics(request: Request, call_next: Any) -> Response:
    started = time.perf_counter()
    status_code = 500
    try:
        response: Response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", None)
        if route and route.startswith("/v1/"):
            SERVER_REQUESTS_TOTAL.labels(route=route, status_code=str(status_code)).inc()
            SERVER_LATENCY_SECONDS.labels(route=route).observe(time.perf_counter() - started)


@app.exception_handler(ModelVersionNotFoundError)
async def _model_not_found(_request: Request, _exc: ModelVersionNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": "Model version is not registered."})


@app.exception_handler(TimeoutError)
async def _inference_timeout(_request: Request, _exc: TimeoutError) -> JSONResponse:
    return JSONResponse(status_code=504, content={"detail": "Inference exceeded its time limit."})


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus metrics; reachable only on the internal network."""
    engine = _engine
    MODELS_LOADED.set(len(engine._loaded) if engine is not None else 0)
    GPU_MEMORY_USED_BYTES.set(
        torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    )
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models/{model_name}/reference-scores")
def reference_scores(
    model_name: Literal["matching", "ranking", "skill_gap", "career_path"],
    _svc: dict[str, Any] = Depends(require_service_auth),
) -> dict[str, Any]:
    return {"scores": get_inference_engine().reference_scores(model_name)}


# Must accept everything the backend can send: it ranks up to 100 candidates, and a profile can
# combine 100 explicit skills with skills extracted from the resume. Tighter limits here turned
# valid user requests into 503s in remote mode only.
_MAX_CANDIDATES = 200
_MAX_SKILLS = 1000


class CandidateIn(BaseModel):
    candidate_id: str = Field(..., max_length=128)
    current_role: str = Field(default="", max_length=256)
    skills: list[str] = Field(default_factory=list, max_length=_MAX_SKILLS)
    years_experience: float = Field(default=0.0, ge=0.0, le=60.0)
    education_level: str = Field(default="bachelors", max_length=160)
    summary: str = Field(default="", max_length=8000)
    certifications: list[str] = Field(default_factory=list, max_length=50)
    job_history: list[str] = Field(default_factory=list, max_length=50)
    current_role_category: str = Field(default="", max_length=128)


class JobIn(BaseModel):
    job_id: str = Field(..., max_length=128)
    title: str = Field(..., max_length=256)
    required_skills: list[str] = Field(default_factory=list, max_length=_MAX_SKILLS)
    preferred_skills: list[str] = Field(default_factory=list, max_length=_MAX_SKILLS)
    min_experience_years: float = Field(default=0.0, ge=0.0, le=40.0)
    education_requirement: str = Field(default="bachelors", max_length=160)
    description: str = Field(default="", max_length=12000)
    responsibilities: str = Field(default="", max_length=12000)
    role_category: str = Field(default="", max_length=128)


class BatchMatchRequest(BaseModel):
    candidates: list[CandidateIn] = Field(..., max_length=_MAX_CANDIDATES)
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
