"""ML Operations endpoints: model registry, metrics, drift monitoring, experiments, and health."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    AuthContext,
    get_inference_engine,
    require_permission,
    require_platform_permission,
)
from backend.app.core.security import Permission, PlatformPermission
from backend.app.database.session import get_db
from backend.app.schemas.ml import ModelPromoteRequest
from backend.app.services.mlops_service import MLOpsService
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/ml", tags=["ML Operations"])


@router.get("/models")
def list_models(
    model_name: str | None = Query(default=None),
    auth: AuthContext = Depends(require_permission(Permission.ML_READ)),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    items = MLOpsService(db, engine).list_models(model_name=model_name)
    return {"items": items, "total": len(items)}


@router.get("/models/{version:path}")
def get_model_version(
    version: str,
    auth: AuthContext = Depends(require_permission(Permission.ML_READ)),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    return MLOpsService(db, engine).get_model_detail(version)


@router.post("/models/promote")
def promote_model(
    payload: ModelPromoteRequest,
    auth: AuthContext = Depends(require_platform_permission(PlatformPermission.PLATFORM_MODEL_PROMOTE)),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    return MLOpsService(db, engine).promote_model(
        auth,
        model_name=payload.model_name,
        version=payload.version,
    )


@router.get("/experiments")
def list_experiments(
    auth: AuthContext = Depends(require_permission(Permission.ML_READ)),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    items = MLOpsService(db, engine).list_experiments()
    return {"items": items, "total": len(items)}


@router.get("/metrics")
def get_ml_metrics(
    auth: AuthContext = Depends(require_permission(Permission.ML_READ)),
    db: Session = Depends(get_db),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    return MLOpsService(db, engine).get_ml_metrics_and_drift(auth.organization_id)


@router.get("/health")
def get_ml_health(
    auth: AuthContext = Depends(require_permission(Permission.ML_READ)),
    engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    return engine.health()
