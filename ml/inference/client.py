"""Authenticated HTTP client for INFERENCE_MODE=remote (F-10).

Connects FastAPI backend/Celery workers to the standalone `ml/inference/server.py`
service over bounded HTTP pools using short-lived signed service JWTs.
Never falls back silently to local inference when remote mode is configured.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from backend.app.core.logging import request_id_ctx
from backend.app.core.service_auth import create_inference_service_token
from ml.inference.engine import CandidatePayload, JobPayload
from ml.inference.errors import InferenceUnavailableError, ModelVersionNotFoundError
from ml.registry.store import ModelRegistry


class RemoteInferenceClient:
    """Drop-in InferenceEngine-compatible HTTP client for remote model serving."""

    def __init__(
        self,
        *,
        base_url: str,
        service_secret: str,
        registry_dir: Path | str = "./models_store",
        timeout_seconds: float = 15.0,
        token_ttl_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        clean_url = base_url.strip().rstrip("/")
        if not clean_url or not (clean_url.startswith("http://") or clean_url.startswith("https://")):
            raise ValueError(
                f"INFERENCE_MODE=remote requires a valid http(s) INFERENCE_SERVICE_URL, got '{base_url}'."
            )
        if not service_secret or len(service_secret) < 32:
            raise ValueError("INFERENCE_MODE=remote requires INFERENCE_SERVICE_SECRET (>= 32 chars).")

        self.base_url = clean_url
        self._service_secret = service_secret
        self._token_ttl_seconds = token_ttl_seconds
        self.device = "remote"
        self.registry = ModelRegistry(registry_dir)
        self._loaded: dict[tuple[str, str], Any] = {}

        timeout = httpx.Timeout(
            connect=min(3.0, timeout_seconds),
            read=timeout_seconds,
            write=min(5.0, timeout_seconds),
            pool=min(3.0, timeout_seconds),
        )
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            limits=limits,
            transport=transport,
        )

    def _auth_headers(self) -> dict[str, str]:
        req_id = request_id_ctx.get()
        token = create_inference_service_token(
            secret=self._service_secret,
            ttl_seconds=self._token_ttl_seconds,
            request_id=req_id,
        )
        headers = {"Authorization": f"Bearer {token}"}
        if req_id:
            headers["X-Request-ID"] = req_id
        return headers

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._client.post(path, json=payload, headers=self._auth_headers())
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Remote inference service timed out on {path}.") from exc
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError(
                f"Remote inference service unreachable on {path}: {type(exc).__name__}"
            ) from exc

        if resp.status_code == 404:
            raise ModelVersionNotFoundError("Requested model version is not registered.")
        if resp.status_code == 504:
            raise TimeoutError(f"Remote inference exceeded its time limit on {path}.")
        if resp.status_code >= 500 or resp.status_code == 429:
            raise InferenceUnavailableError(f"Remote inference error ({resp.status_code}) on {path}.")
        if resp.status_code >= 400:
            # The body may echo candidate data, so only the status is reported
            raise RuntimeError(f"Remote inference rejected the request ({resp.status_code}) on {path}.")
        data: dict[str, Any] = resp.json()
        return data

    def load_all_available(self) -> dict[str, str]:
        """Probe remote readiness without silently falling back to local weights."""
        h = self.health()
        return {"remote_inference": "ready" if h.get("ready") else "unavailable"}

    def shutdown(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        try:
            resp = self._client.get("/ready", headers=self._auth_headers())
            if resp.status_code == 200:
                body: dict[str, Any] = resp.json()
                return {**body, "mode": "remote"}
            return {"ready": False, "mode": "remote", "status_code": resp.status_code}
        except httpx.HTTPError as exc:
            return {"ready": False, "mode": "remote", "error": type(exc).__name__}

    def reference_scores(self, model_name: str = "matching") -> list[float]:
        try:
            resp = self._client.get(
                f"/v1/models/{model_name}/reference-scores", headers=self._auth_headers()
            )
            if resp.status_code != 200:
                return []
            return [float(s) for s in resp.json().get("scores", [])]
        except httpx.HTTPError:
            return []

    def score_match(
        self,
        candidate: CandidatePayload,
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        batch = self.batch_match([candidate], job, model_version=model_version)
        first: dict[str, Any] = batch["results"][0]
        return first

    def batch_match(
        self,
        candidates: list[CandidatePayload],
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/match/batch",
            {
                "candidates": [asdict(c) for c in candidates],
                "job": asdict(job),
                "model_version": model_version,
            },
        )

    def rank_candidates(
        self,
        candidates: list[CandidatePayload],
        job: JobPayload,
        *,
        matching_version: str | None = None,
        ranking_version: str | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/rank",
            {
                "candidates": [asdict(c) for c in candidates],
                "job": asdict(job),
                "model_version": ranking_version,
                "matching_version": matching_version,
            },
        )

    def analyze_skill_gaps(
        self,
        candidate: CandidatePayload,
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/skill-gaps",
            {
                "candidates": [asdict(candidate)],
                "job": asdict(job),
                "model_version": model_version,
            },
        )

    def recommend_career_paths(
        self,
        candidate: CandidatePayload,
        *,
        top_k: int = 5,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        return self._post(
            "/v1/career-path",
            {
                "candidate": asdict(candidate),
                "top_k": top_k,
                "model_version": model_version,
            },
        )
