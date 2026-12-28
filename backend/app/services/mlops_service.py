"""MLOps observability, model registry management, experiment history, and drift monitoring service."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthContext
from backend.app.core.exceptions import AuthorizationError, NotFoundError, ValidationAppError
from backend.app.core.logging import request_id_ctx
from backend.app.core.security import PlatformPermission
from backend.app.models import User
from backend.app.repositories.talent import AuditRepository, OrganizationRepository
from ml.inference.engine import InferenceEngine
from ml.monitoring.drift import MIN_DRIFT_SAMPLES, run_drift_analysis
from ml.registry.store import RegisteredModelRecord, RegistryError


def _public_record(record: RegisteredModelRecord) -> dict[str, Any]:
    """Registry record without the server's absolute filesystem path."""
    return {**record.to_dict(), "artifact_dir": f"{record.model_name}/{record.version}"}


class MLOpsService:
    def __init__(self, db: Session, engine: InferenceEngine) -> None:
        self.db = db
        self.engine = engine
        self.org_repo = OrganizationRepository(db)
        self.audit = AuditRepository(db)

    def list_models(self, model_name: str | None = None) -> list[dict[str, Any]]:
        return [_public_record(rec) for rec in self.engine.registry.list_models(model_name)]

    def get_model_detail(self, version_ref: str) -> dict[str, Any]:
        """Look up model by `<model_name>:<version>` or bare `<version>` (defaults to matching)."""
        if ":" in version_ref:
            model_name, version = version_ref.split(":", 1)
        else:
            model_name, version = "matching", version_ref

        record = self.engine.registry.get_version(model_name, version)
        if record is None:
            raise NotFoundError(f"Model version '{version_ref}' not found.")

        history_path = Path(record.artifact_dir) / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        return {
            **_public_record(record),
            "training_history": history,
        }

    def promote_model(
        self,
        auth: AuthContext,
        *,
        model_name: str,
        version: str,
    ) -> dict[str, Any]:
        """Promote a registered model version globally (platform-admin capability required).

        Enforces authorization at the service boundary by re-verifying the actor's
        server-side platform privilege from the database before any registry mutation.
        """
        req_id = request_id_ctx.get()
        actor_user = self.db.get(User, auth.user_id)
        is_authorized = (
            actor_user is not None
            and actor_user.is_active
            and bool(actor_user.is_platform_admin)
            and auth.has_platform_permission(PlatformPermission.PLATFORM_MODEL_PROMOTE)
        )
        if not is_authorized:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="ml.model_promote_denied",
                resource_type="model_version",
                resource_id=f"{model_name}:{version}",
                metadata={
                    "model_name": model_name,
                    "requested_version": version,
                    "actor_tenant_role": auth.role,
                    "platform_authorization_context": "denied",
                    "result": "denied",
                    "request_id": req_id,
                },
            )
            self.db.commit()
            raise AuthorizationError(
                "Global model promotion requires explicit platform administrator authorization."
            )

        current_active = self.engine.registry.get_version(model_name)
        previous_version = (
            current_active.version
            if current_active is not None and current_active.stage == "production"
            else None
        )

        try:
            rec = self.engine.registry.promote_to_production(
                model_name,
                version,
                approver_id=str(auth.user_id),
                reason=f"platform_admin_api_promotion:{req_id}",
            )
        except RegistryError as exc:
            self.audit.record(
                organization_id=auth.organization_id,
                actor_user_id=auth.user_id,
                action="ml.model_promote_failed",
                resource_type="model_version",
                resource_id=f"{model_name}:{version}",
                metadata={
                    "model_name": model_name,
                    "previous_version": previous_version,
                    "requested_version": version,
                    "platform_authorization_context": "platform_admin",
                    "result": "failed",
                    "request_id": req_id,
                },
            )
            self.db.commit()
            raise ValidationAppError(str(exc)) from exc

        self.audit.record(
            organization_id=auth.organization_id,
            actor_user_id=auth.user_id,
            action="ml.model_promoted",
            resource_type="model_version",
            resource_id=f"{model_name}:{version}",
            metadata={
                "model_name": model_name,
                "previous_version": previous_version,
                "requested_version": version,
                "stage": rec.stage,
                "platform_authorization_context": "platform_admin",
                "result": "promoted",
                "request_id": req_id,
            },
        )
        self.db.commit()
        return _public_record(rec)

    def get_ml_metrics_and_drift(self, organization_id: uuid.UUID) -> dict[str, Any]:
        logs = self.org_repo.list_inference_logs(organization_id=organization_id, limit=200)
        latencies = [log.latency_ms for log in logs]
        by_model: dict[str, list[float]] = {}
        live_matching_scores: list[float] = []
        # Only scores of the active version are comparable with its reference distribution
        active_matching = self.engine.registry.get_version("matching")

        for log in logs:
            by_model.setdefault(log.model_name, []).append(log.latency_ms)
            if (
                log.model_name == "matching"
                and active_matching is not None
                and log.model_version == active_matching.version
            ):
                scores = (log.prediction_summary_json or {}).get("scores", [])
                live_matching_scores.extend(float(s) for s in scores)

        # Compare live matching scores against registered model reference test scores
        drift_summary: dict[str, Any] | None = None
        if active_matching is not None:
            ref_scores = self.engine.reference_scores("matching")
            if ref_scores and len(live_matching_scores) >= MIN_DRIFT_SAMPLES:
                report = run_drift_analysis(
                    model_name="matching",
                    reference_scores=np.array(ref_scores, dtype=np.float64),
                    current_scores=np.array(live_matching_scores, dtype=np.float64),
                )
                drift_summary = report.to_dict()
            else:
                drift_summary = {
                    "model_name": "matching",
                    "overall_status": "insufficient_live_samples",
                    "reference_size": len(ref_scores),
                    "current_size": len(live_matching_scores),
                    "note": f"At least {MIN_DRIFT_SAMPLES} live matching scores are required for drift.",
                }

        def _pct(arr: list[float], p: float) -> float:
            return round(float(np.percentile(arr, p)), 3) if arr else 0.0

        return {
            "total_inferences_logged": len(logs),
            "latency_ms": {
                "p50": _pct(latencies, 50),
                "p95": _pct(latencies, 95),
                "p99": _pct(latencies, 99),
            },
            "per_model_counts": {k: len(v) for k, v in by_model.items()},
            "drift_report": drift_summary,
            "recent_inferences": [
                {
                    "id": str(log.id),
                    "model_name": log.model_name,
                    "model_version": log.model_version,
                    "task_type": log.task_type,
                    "batch_size": log.batch_size,
                    "latency_ms": round(log.latency_ms, 3),
                    "device": log.device,
                    "status": log.status,
                    "mean_score": (log.prediction_summary_json or {}).get("mean_score"),
                    "created_at": log.created_at.isoformat(),
                }
                for log in logs[:25]
            ],
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        """Return training experiments with full config, dataset lineage, and epoch histories."""
        records = self.engine.registry.list_models()
        experiments: list[dict[str, Any]] = []
        for rec in records:
            hist_path = Path(rec.artifact_dir) / "training_history.json"
            history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
            experiments.append(
                {
                    "model_name": rec.model_name,
                    "version": rec.version,
                    "stage": rec.stage,
                    "data_origin": rec.data_origin,
                    "dataset_version": rec.dataset_version,
                    "git_revision": rec.git_revision,
                    "seed": rec.seed,
                    "mlflow_run_id": rec.mlflow_run_id,
                    "artifact_checksum_sha256": rec.artifact_checksum_sha256,
                    "registered_at": rec.registered_at,
                    "metrics": rec.metrics,
                    "training_history": history,
                }
            )
        return experiments
