"""Training utilities: deterministic seeding, device resolution, feature builders, and MLflow logging."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.datasets.taxonomy import TalentTaxonomy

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


class MLflowTracker:
    """Safe MLflow experiment tracker supporting local file tracking URIs."""

    def __init__(self, experiment_name: str, tracking_uri: str | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.experiment_name = experiment_name
        self.tracking_uri: str = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "file:./mlruns"
        self._mlflow: Any = None
        self.run_id: str | None = None

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> Any:
        if not self.enabled:
            return nullcontext()
        try:
            import mlflow

            self._mlflow = mlflow
            uri = self.tracking_uri
            if uri.startswith("file:"):
                raw_path = Path(uri.removeprefix("file:")).resolve()
                raw_path.mkdir(parents=True, exist_ok=True)
                uri = raw_path.as_uri()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.experiment_name)
            run = mlflow.start_run(run_name=run_name, tags=tags or {})
            self.run_id = run.info.run_id
            return run
        except Exception:
            self.enabled = False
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
        with suppress(Exception):
            self._mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        with suppress(Exception):
            self._mlflow.log_metrics(clean, step=step)

    def log_artifacts(self, local_dir: Path) -> None:
        if not self.enabled or self._mlflow is None:
            return
        with suppress(Exception):
            self._mlflow.log_artifacts(str(local_dir))
