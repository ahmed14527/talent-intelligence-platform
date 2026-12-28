"""Training utilities: deterministic seeding, device resolution, feature builders, and MLflow logging."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import torch

from ml.datasets.taxonomy import TalentTaxonomy

_logger = logging.getLogger(__name__)

DEGREE_TO_IDX: dict[str, int] = {
    "bootcamp": 0,
    "associate": 1,
    "bachelors": 2,
    "masters": 3,
    "phd": 4,
}


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve torch device safely without breaking CPU deployments."""
    req = requested.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def get_git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip()
    except Exception:
        return "unknown"


def compute_config_hash(config: dict[str, Any]) -> str:
    serialized = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:16]


def build_candidate_struct_vector(
    skills: list[str],
    years_experience: float,
    education_level: str,
    certifications_count: int,
    taxonomy: TalentTaxonomy,
) -> list[float]:
    """Build numeric + multi-hot candidate feature vector (length = len(skill_vocab) + 3)."""
    skill_vec = taxonomy.encode_skills_multihot(skills)
    years_norm = min(1.0, max(0.0, float(years_experience) / 20.0))
    edu_norm = DEGREE_TO_IDX.get(education_level.lower(), 2) / 4.0
    cert_norm = min(1.0, float(certifications_count) / 5.0)
    return skill_vec + [years_norm, edu_norm, cert_norm]


def build_job_struct_vector(
    required_skills: list[str],
    preferred_skills: list[str],
    min_experience_years: float,
    education_requirement: str,
    taxonomy: TalentTaxonomy,
) -> list[float]:
    """Build numeric + multi-hot job feature vector (length = 2 * len(skill_vocab) + 2)."""
    req_vec = taxonomy.encode_skills_multihot(required_skills)
    pref_vec = taxonomy.encode_skills_multihot(preferred_skills)
    exp_norm = min(1.0, max(0.0, float(min_experience_years) / 20.0))
    edu_norm = DEGREE_TO_IDX.get(education_requirement.lower(), 2) / 4.0
    return req_vec + pref_vec + [exp_norm, edu_norm]


def compute_pair_ranking_features(
    *,
    candidate_skills: list[str],
    candidate_years: float,
    candidate_education: str,
    candidate_role_category: str,
    job_required_skills: list[str],
    job_preferred_skills: list[str],
    job_min_years: float,
    job_education: str,
    job_role_category: str,
    semantic_similarity: float,
    calibrated_confidence: float,
    taxonomy: TalentTaxonomy,
) -> list[float]:
    """Compute the 10-dimensional feature vector consumed by Model B (Candidate Ranking)."""
    c_set = {taxonomy.normalize_skill(s)[0] for s in candidate_skills}
    req_set = {taxonomy.normalize_skill(s)[0] for s in job_required_skills}
    pref_set = {taxonomy.normalize_skill(s)[0] for s in job_preferred_skills}

    req_overlap = len(c_set & req_set) / max(1, len(req_set))
    pref_overlap = len(c_set & pref_set) / max(1, len(pref_set)) if pref_set else 0.5

    missing_req = req_set - c_set
    transfer_credit = 0.0
    for ms in missing_req:
        sources = taxonomy.find_transferable_sources(c_set, ms)
        if sources:
            transfer_credit += sources[0][1] * 0.5
    transferable_ratio = transfer_credit / max(1, len(req_set))

    exp_diff = candidate_years - job_min_years
    experience_fit = 1.0 if exp_diff >= 0 else max(0.0, 1.0 + exp_diff / 4.0)
    c_deg = DEGREE_TO_IDX.get(candidate_education.lower(), 2)
    j_deg = DEGREE_TO_IDX.get(job_education.lower(), 2)
    education_fit = 1.0 if c_deg >= j_deg else 0.65
    role_alignment = 1.0 if candidate_role_category.lower() == job_role_category.lower() else 0.0
    experience_ratio = min(2.0, candidate_years / max(1.0, job_min_years)) / 2.0
    skill_count_norm = min(1.0, len(c_set) / 15.0)

    return [
        float(semantic_similarity),
        float(calibrated_confidence),
        float(req_overlap),
        float(pref_overlap),
        float(transferable_ratio),
        float(experience_fit),
        float(education_fit),
        float(role_alignment),
        float(experience_ratio),
        float(skill_count_norm),
    ]


def normalize_mlflow_tracking_uri(raw_uri: str) -> tuple[str, Path | None]:
    """Convert any local path, file:// URI, or http(s):// URI into a valid MLflow tracking URI.

    Fixes F-09 (WinError 161 on sequential Windows runs): uses `urllib.parse.urlparse` +
    `urllib.request.url2pathname` instead of stripping `file:` and passing `///D:/...` to Path().
    """
    uri = raw_uri.strip()
    parsed = urlparse(uri)

    # Remote HTTP/HTTPS/Databricks/SQL tracking servers remain untouched URIs
    if parsed.scheme in ("http", "https", "databricks", "postgresql", "mysql", "sqlite", "mssql"):
        return uri, None

    # Windows drive letter parsed as scheme (e.g. "D:\\mlruns" -> scheme="d")
    if len(parsed.scheme) == 1 and parsed.scheme.isalpha():
        local_path = Path(uri).resolve()
        return local_path.as_uri(), local_path

    if parsed.scheme == "file":
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raw_fs = f"//{parsed.netloc}{parsed.path}"
        else:
            raw_fs = parsed.path
        fs_path_str = url2pathname(raw_fs)
        # Handle relative `file:./mlruns` where urlparse puts `./mlruns` in `path`
        local_path = Path(fs_path_str).resolve()
        return local_path.as_uri(), local_path

    # Plain relative or POSIX path
    local_path = Path(uri).resolve()
    return local_path.as_uri(), local_path


class MLflowTracker:
    """Reliable MLflow experiment tracker supporting Windows/POSIX file URIs and HTTP servers (F-09)."""

    def __init__(self, experiment_name: str, tracking_uri: str | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.experiment_name = experiment_name
        self.tracking_uri: str = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "file:./mlruns"
        self._mlflow: Any = None
        self.run_id: str | None = None
        self.last_error: str | None = None
        self.tracking_status: str = "disabled" if not enabled else "pending"

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> Any:
        if not self.enabled:
            self.tracking_status = "disabled"
            return nullcontext()
        try:
            # Bound MLflow HTTP retries/timeout so unreachable tracking servers fail fast
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "1")
            import mlflow

            self._mlflow = mlflow
            normalized_uri, local_dir = normalize_mlflow_tracking_uri(self.tracking_uri)
            if local_dir is not None:
                local_dir.mkdir(parents=True, exist_ok=True)
                # MLflow 3 refuses directory stores unless asked; existing ./mlruns history uses one
                os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

            # Avoid stale nested active runs leaking across sequential trainings
            if mlflow.active_run() is not None:
                mlflow.end_run()

            mlflow.set_tracking_uri(normalized_uri)
            mlflow.set_experiment(self.experiment_name)
            run = mlflow.start_run(run_name=run_name, tags=tags or {})
            self.run_id = run.info.run_id
            self.last_error = None
            self.tracking_status = "logged"
            return run
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.tracking_status = "failed"
            self.enabled = False
            self.run_id = None
            _logger.warning(
                "MLflow tracking failed for experiment '%s' (uri=%s): %s",
                self.experiment_name,
                self.tracking_uri,
                self.last_error,
            )
            return nullcontext()

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        flat: dict[str, str] = {}
        for k, v in params.items():
            if isinstance(v, (dict, list)):
                flat[k] = json.dumps(v)[:250]
            else:
                flat[k] = str(v)[:250]
        try:
            self._mlflow.log_params(flat)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            _logger.warning("MLflow log_params failed: %s", self.last_error)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        try:
            self._mlflow.log_metrics(clean, step=step)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            _logger.warning("MLflow log_metrics failed: %s", self.last_error)

    def log_artifacts(self, local_dir: Path) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            self._mlflow.log_artifacts(str(local_dir))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            _logger.warning("MLflow log_artifacts failed: %s", self.last_error)
