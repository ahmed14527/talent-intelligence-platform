"""Canonical Versioned Feature Contract for Model B (Candidate Ranking) — F-08.

Shared identically by offline training (using Out-of-Fold Model A predictions on `train`
and held-out Model A predictions on `val`/`test`) and online serving (`InferenceEngine`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ml.datasets.taxonomy import TalentTaxonomy
from ml.preprocessing.skill_extractor import normalize_skill_list
from ml.training.utils import DEGREE_TO_IDX

RANKING_FEATURE_CONTRACT_VERSION = "ranking_feature_contract:v2"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str
    value_range: tuple[float, float]
    source: str
    missing_value_default: float
    semantics: str


RANKING_FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="semantic_similarity",
        dtype="float32",
        value_range=(-1.0, 1.0),
        source="model_a_matching",
        missing_value_default=0.0,
        semantics="Model A similarity score (cosine or cross-attention blended) from upstream matching model (OOF on train, checkpoint on val/test/serving).",
    ),
    FeatureSpec(
        name="calibrated_confidence",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="model_a_matching",
        missing_value_default=0.5,
        semantics="Model A Platt-calibrated match confidence in [0, 1] (OOF on train, checkpoint on val/test/serving).",
    ),
    FeatureSpec(
        name="req_skill_overlap",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="taxonomy_overlap",
        missing_value_default=0.0,
        semantics="Fraction of job required canonical skills present in candidate profile.",
    ),
    FeatureSpec(
        name="pref_skill_overlap",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="taxonomy_overlap",
        missing_value_default=0.5,
        semantics="Fraction of job preferred canonical skills present in candidate profile (0.5 if job lists no preferred skills).",
    ),
    FeatureSpec(
        name="transferable_ratio",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="taxonomy_transfer_graph",
        missing_value_default=0.0,
        semantics="Taxonomy-grounded transferable skill credit across missing required skills (capped to [0, 1]).",
    ),
    FeatureSpec(
        name="experience_fit",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="structured_numeric",
        missing_value_default=0.0,
        semantics="1.0 if candidate_years >= job_min_years else max(0.0, 1.0 + (diff / 4.0)).",
    ),
    FeatureSpec(
        name="education_fit",
        dtype="float32",
        value_range=(0.65, 1.0),
        source="structured_ordinal",
        missing_value_default=0.65,
        semantics="1.0 if candidate degree rank >= job education requirement rank else 0.65.",
    ),
    FeatureSpec(
        name="role_alignment",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="taxonomy_occupation",
        missing_value_default=0.0,
        semantics="1.0 if candidate current_role_category matches job role_category else 0.0.",
    ),
    FeatureSpec(
        name="experience_ratio",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="structured_numeric",
        missing_value_default=0.0,
        semantics="min(2.0, candidate_years / max(1.0, job_min_years)) / 2.0.",
    ),
    FeatureSpec(
        name="skill_count_norm",
        dtype="float32",
        value_range=(0.0, 1.0),
        source="structured_numeric",
        missing_value_default=0.0,
        semantics="min(1.0, len(normalized_candidate_skills) / 15.0).",
    ),
)

CANONICAL_RANKING_FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in RANKING_FEATURE_SPECS)


class FeatureContractError(ValueError):
    """Raised when training or serving features violate the versioned feature contract."""


def get_ranking_feature_contract_metadata(
    upstream_matching_version: str | None = None,
) -> dict[str, Any]:
    specs_dicts = [asdict(s) for s in RANKING_FEATURE_SPECS]
    fingerprint_payload = json.dumps(
        {
            "contract_version": RANKING_FEATURE_CONTRACT_VERSION,
            "feature_names": list(CANONICAL_RANKING_FEATURE_NAMES),
            "specs": specs_dicts,
        },
        sort_keys=True,
    ).encode("utf-8")
    schema_sha256 = hashlib.sha256(fingerprint_payload).hexdigest()
    return {
        "contract_version": RANKING_FEATURE_CONTRACT_VERSION,
        "schema_sha256": schema_sha256,
        "num_features": len(RANKING_FEATURE_SPECS),
        "feature_names": list(CANONICAL_RANKING_FEATURE_NAMES),
        "upstream_matching_version": upstream_matching_version,
        "specs": specs_dicts,
    }


def extract_canonical_ranking_features(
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
    """Single canonical feature extraction function used by BOTH training and online serving."""
    if not np.isfinite(semantic_similarity) or not np.isfinite(calibrated_confidence):
        raise FeatureContractError("Non-finite Model A similarity or confidence supplied to ranker.")

    c_set = set(normalize_skill_list(candidate_skills, taxonomy))
    req_set = set(normalize_skill_list(job_required_skills, taxonomy))
    pref_set = set(normalize_skill_list(job_preferred_skills, taxonomy)) - req_set

    req_overlap = len(c_set & req_set) / max(1, len(req_set))
    pref_overlap = len(c_set & pref_set) / max(1, len(pref_set)) if pref_set else 0.5

    missing_req = req_set - c_set
    transfer_credit = 0.0
    for ms in missing_req:
        sources = taxonomy.find_transferable_sources(c_set, ms)
        if sources:
            transfer_credit += sources[0][1] * 0.5
    transferable_ratio = min(1.0, max(0.0, transfer_credit / max(1, len(req_set))))

    c_years = max(0.0, float(candidate_years))
    j_min_years = max(0.0, float(job_min_years))
    exp_diff = c_years - j_min_years
    experience_fit = 1.0 if exp_diff >= 0 else max(0.0, 1.0 + exp_diff / 4.0)
    c_deg = DEGREE_TO_IDX.get(str(candidate_education or "bachelors").lower(), 2)
    j_deg = DEGREE_TO_IDX.get(str(job_education or "bachelors").lower(), 2)
    education_fit = 1.0 if c_deg >= j_deg else 0.65
    role_alignment = (
        1.0
        if str(candidate_role_category or "").strip().lower()
        == str(job_role_category or "").strip().lower()
        and str(job_role_category or "").strip() != ""
        else 0.0
    )
    experience_ratio = min(2.0, c_years / max(1.0, j_min_years)) / 2.0
    skill_count_norm = min(1.0, len(c_set) / 15.0)

    sim_clipped = float(np.clip(float(semantic_similarity), -1.0, 1.0))
    conf_clipped = float(np.clip(float(calibrated_confidence), 0.0, 1.0))

    vec = [
        sim_clipped,
        conf_clipped,
        float(req_overlap),
        float(pref_overlap),
        float(transferable_ratio),
        float(experience_fit),
        float(education_fit),
        float(role_alignment),
        float(experience_ratio),
        float(skill_count_norm),
    ]
    validate_ranking_feature_matrix(np.asarray([vec], dtype=np.float32))
    return vec


def validate_ranking_feature_matrix(
    features: np.ndarray,
    *,
    expected_contract_version: str | None = None,
    expected_schema_sha256: str | None = None,
) -> None:
    """Fail safely on missing, NaN/Inf, wrong-shape, or mismatched feature contracts."""
    meta = get_ranking_feature_contract_metadata()
    if expected_contract_version and expected_contract_version != meta["contract_version"]:
        raise FeatureContractError(
            f"Ranking feature contract mismatch: expected '{expected_contract_version}', "
            f"runtime provides '{meta['contract_version']}'."
        )
    if expected_schema_sha256 and expected_schema_sha256 != meta["schema_sha256"]:
        raise FeatureContractError(
            f"Ranking feature schema SHA-256 mismatch: expected '{expected_schema_sha256}', "
            f"runtime provides '{meta['schema_sha256']}'."
        )
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != len(RANKING_FEATURE_SPECS):
        raise FeatureContractError(
            f"Expected 2D feature matrix of width {len(RANKING_FEATURE_SPECS)}, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise FeatureContractError("Ranking feature matrix contains NaN or Inf values.")
