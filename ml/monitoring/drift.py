"""Statistical & embedding distribution drift detection engine.

Implements:
- Population Stability Index (PSI) for prediction score & feature drift
- Two-sample Kolmogorov-Smirnov (KS) test & Wasserstein distance
- Embedding centroid cosine shift & norm shift for representation drift
- Actionable severity thresholds (healthy | warning | critical)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

# PSI over 10 bins is dominated by sampling noise below a few dozen observations
MIN_DRIFT_SAMPLES = 30


@dataclass
class FeatureDriftResult:
    name: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    wasserstein: float
    status: str  # healthy | warning | critical


@dataclass
class DriftReport:
    model_name: str
    generated_at: str
    reference_size: int
    current_size: int
    prediction_drift: FeatureDriftResult
    feature_drifts: list[FeatureDriftResult]
    embedding_cosine_shift: float | None
    overall_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current distributions."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.size < 2 or cur.size < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_hist / max(1, ref.size), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(1, cur.size), eps, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def _classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return "critical"
    if psi >= 0.10:
        return "warning"
    return "healthy"


def evaluate_univariate_drift(name: str, reference: np.ndarray, current: np.ndarray) -> FeatureDriftResult:
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    psi = compute_psi(ref, cur)
    if ref.size >= 2 and cur.size >= 2:
        ks = ks_2samp(ref, cur)
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        w_dist = float(wasserstein_distance(ref, cur))
    else:
        ks_stat, ks_p, w_dist = 0.0, 1.0, 0.0
    return FeatureDriftResult(
        name=name,
        psi=round(psi, 4),
        ks_statistic=round(ks_stat, 4),
        ks_pvalue=round(ks_p, 4),
        wasserstein=round(w_dist, 4),
        status=_classify_psi(psi),
    )


def compute_embedding_drift(
    reference_embeddings: np.ndarray, current_embeddings: np.ndarray
) -> float:
    """Compute cosine distance (1 - cosine_similarity) between reference and current embedding centroids."""
    ref = np.asarray(reference_embeddings, dtype=np.float64)
    cur = np.asarray(current_embeddings, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        return 0.0
    ref_mean = ref.mean(axis=0)
    cur_mean = cur.mean(axis=0)
    denom = (np.linalg.norm(ref_mean) * np.linalg.norm(cur_mean)) + 1e-12
    cosine_sim = float(np.dot(ref_mean, cur_mean) / denom)
    return round(float(max(0.0, 1.0 - cosine_sim)), 4)


def run_drift_analysis(
    *,
    model_name: str,
    reference_scores: np.ndarray,
    current_scores: np.ndarray,
    reference_features: dict[str, np.ndarray] | None = None,
    current_features: dict[str, np.ndarray] | None = None,
    reference_embeddings: np.ndarray | None = None,
    current_embeddings: np.ndarray | None = None,
) -> DriftReport:
    """Compute comprehensive prediction, feature, and embedding drift report."""
    pred_drift = evaluate_univariate_drift("prediction_score", reference_scores, current_scores)
    feat_drifts: list[FeatureDriftResult] = []
    if reference_features and current_features:
        for fname in sorted(set(reference_features.keys()) & set(current_features.keys())):
            feat_drifts.append(
                evaluate_univariate_drift(fname, reference_features[fname], current_features[fname])
            )

    emb_shift: float | None = None
    if reference_embeddings is not None and current_embeddings is not None:
        emb_shift = compute_embedding_drift(reference_embeddings, current_embeddings)

    statuses = [pred_drift.status] + [f.status for f in feat_drifts]
    if emb_shift is not None:
        if emb_shift >= 0.20:
            statuses.append("critical")
        elif emb_shift >= 0.08:
            statuses.append("warning")

    if "critical" in statuses:
        overall = "critical"
    elif "warning" in statuses:
        overall = "warning"
    else:
        overall = "healthy"

    return DriftReport(
        model_name=model_name,
        generated_at=datetime.now(UTC).isoformat(),
        reference_size=int(len(reference_scores)),
        current_size=int(len(current_scores)),
        prediction_drift=pred_drift,
        feature_drifts=feat_drifts,
        embedding_cosine_shift=emb_shift,
        overall_status=overall,
    )
