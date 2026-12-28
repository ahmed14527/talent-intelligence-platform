"""Rigorous evaluation metrics for all 4 Talent Intelligence models.

Includes:
- Ranking: NDCG@5, NDCG@10, MRR, MAP, Precision@K, Recall@K (grouped by job_id)
- Matching & Calibration: ROC-AUC, F1, Accuracy, Expected Calibration Error (ECE), Brier score
- Skill Gap: Micro/Macro F1, AUROC, Importance MAE
- Career Path: Multi-label mAP, Recall@3, Recall@5, Micro-F1
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def dcg_at_k(relevances: Sequence[float] | np.ndarray, k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.sum((2.0**rel - 1.0) / discounts))


def ndcg_at_k(y_true: Sequence[float], y_score: Sequence[float], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain @ K for a single query group."""
    order = np.argsort(-np.asarray(y_score, dtype=np.float64))
    sorted_true = np.asarray(y_true, dtype=np.float64)[order]
    ideal_true = np.sort(np.asarray(y_true, dtype=np.float64))[::-1]
    idcg = dcg_at_k(ideal_true, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(sorted_true, k) / idcg


def mrr_score(y_true_binary: Sequence[int], y_score: Sequence[float]) -> float:
    order = np.argsort(-np.asarray(y_score, dtype=np.float64))
    sorted_rel = np.asarray(y_true_binary, dtype=np.int32)[order]
    pos = np.where(sorted_rel > 0)[0]
    if pos.size == 0:
        return 0.0
    return float(1.0 / (pos[0] + 1))


def average_precision_at_k(y_true_binary: Sequence[int], y_score: Sequence[float], k: int | None = None) -> float:
    order = np.argsort(-np.asarray(y_score, dtype=np.float64))
    sorted_rel = np.asarray(y_true_binary, dtype=np.int32)[order]
    if k is not None:
        sorted_rel = sorted_rel[:k]
    total_rel = int(np.sum(np.asarray(y_true_binary, dtype=np.int32) > 0))
    if total_rel == 0:
        return 0.0
    hits = 0
    precisions: list[float] = []
    for idx, rel in enumerate(sorted_rel, start=1):
        if rel > 0:
            hits += 1
            precisions.append(hits / idx)
    return float(sum(precisions) / total_rel)


def precision_at_k(y_true_binary: Sequence[int], y_score: Sequence[float], k: int) -> float:
    order = np.argsort(-np.asarray(y_score, dtype=np.float64))[:k]
    sorted_rel = np.asarray(y_true_binary, dtype=np.int32)[order]
    return float(np.mean(sorted_rel > 0)) if len(sorted_rel) else 0.0


def recall_at_k(y_true_binary: Sequence[int], y_score: Sequence[float], k: int) -> float:
    total_pos = int(np.sum(np.asarray(y_true_binary, dtype=np.int32) > 0))
    if total_pos == 0:
        return 0.0
    order = np.argsort(-np.asarray(y_score, dtype=np.float64))[:k]
    hits = int(np.sum(np.asarray(y_true_binary, dtype=np.int32)[order] > 0))
    return float(hits / total_pos)


def evaluate_ranking_groups(
    groups: Sequence[tuple[Sequence[float], Sequence[float]]],
    positive_threshold: float = 2.0,
) -> dict[str, float]:
    """Compute macro-averaged ranking metrics across job query groups.

    Each element of `groups` is `(relevance_grades, predicted_scores)` for a single job.
    """
    if not groups:
        return {
            "ndcg_at_5": 0.0,
            "ndcg_at_10": 0.0,
            "mrr": 0.0,
            "map": 0.0,
            "precision_at_5": 0.0,
            "recall_at_5": 0.0,
            "precision_at_10": 0.0,
            "recall_at_10": 0.0,
        }

    ndcg5, ndcg10, mrrs, maps, p5, r5, p10, r10 = [], [], [], [], [], [], [], []
    for y_grade, y_score in groups:
        y_bin = [1 if float(g) >= positive_threshold else 0 for g in y_grade]
        ndcg5.append(ndcg_at_k(y_grade, y_score, 5))
        ndcg10.append(ndcg_at_k(y_grade, y_score, 10))
        mrrs.append(mrr_score(y_bin, y_score))
        maps.append(average_precision_at_k(y_bin, y_score))
        p5.append(precision_at_k(y_bin, y_score, 5))
        r5.append(recall_at_k(y_bin, y_score, 5))
        p10.append(precision_at_k(y_bin, y_score, 10))
        r10.append(recall_at_k(y_bin, y_score, 10))

    return {
        "ndcg_at_5": round(float(np.mean(ndcg5)), 4),
        "ndcg_at_10": round(float(np.mean(ndcg10)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "map": round(float(np.mean(maps)), 4),
        "precision_at_5": round(float(np.mean(p5)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "precision_at_10": round(float(np.mean(p10)), 4),
        "recall_at_10": round(float(np.mean(r10)), 4),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on calibrated probabilities in [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_matching_predictions(
    y_true: np.ndarray,
    raw_similarity: np.ndarray,
    calibrated_prob: np.ndarray,
) -> dict[str, float]:
    """Evaluate semantic matching discrimination + probability calibration quality."""
    y_t = np.asarray(y_true, dtype=np.int32)
    sim = np.asarray(raw_similarity, dtype=np.float64)
    prob = np.clip(np.asarray(calibrated_prob, dtype=np.float64), 0.0, 1.0)
    preds = (prob >= 0.5).astype(np.int32)

    auc = float(roc_auc_score(y_t, sim)) if len(np.unique(y_t)) > 1 else 0.5
    ap = float(average_precision_score(y_t, sim)) if len(np.unique(y_t)) > 1 else 0.0
    prec = float(precision_score(y_t, preds, zero_division=0))
    rec = float(recall_score(y_t, preds, zero_division=0))
    f1 = float(f1_score(y_t, preds, zero_division=0))
    acc = float(np.mean(preds == y_t))
    brier = float(np.mean((prob - y_t) ** 2))
    ece = expected_calibration_error(y_t, prob, n_bins=10)
    return {
        "roc_auc": round(auc, 4),
        "pr_auc": round(ap, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
    }


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    *,
    class_names: Sequence[str] | None = None,
    top_k_coverage_k: int = 5,
) -> dict[str, Any]:
    """Evaluate multi-label models (Model C Skill Gap & Model D Career Path)."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_prob, dtype=np.float64)
    preds = (y_p >= threshold).astype(np.int32)

    micro_f1 = float(f1_score(y_t.ravel(), preds.ravel(), zero_division=0))
    # Macro-F1 across classes with at least one positive support
    active_f1s: list[float] = []
    per_class_ap: list[float] = []
    per_class_summary: dict[str, dict[str, float]] = {}

    for c in range(y_t.shape[1]):
        support = int(np.sum(y_t[:, c]))
        c_prec = float(precision_score(y_t[:, c], preds[:, c], zero_division=0))
        c_rec = float(recall_score(y_t[:, c], preds[:, c], zero_division=0))
        c_f1 = float(f1_score(y_t[:, c], preds[:, c], zero_division=0))
        if support > 0:
            active_f1s.append(c_f1)
        c_ap: float | None = None
        if 0 < support < len(y_t):
            c_ap = float(average_precision_score(y_t[:, c], y_p[:, c]))
            per_class_ap.append(c_ap)
        if class_names is not None and c < len(class_names):
            per_class_summary[class_names[c]] = {
                "support": float(support),
                "precision": round(c_prec, 4),
                "recall": round(c_rec, 4),
                "f1": round(c_f1, 4),
                "ap": round(c_ap, 4) if c_ap is not None else 0.0,
            }

    macro_f1 = float(np.mean(active_f1s)) if active_f1s else 0.0
    mean_ap = float(np.mean(per_class_ap)) if per_class_ap else 0.0

    # Recall@3, Recall@5, and Top-K catalog coverage per sample
    r3_list, r5_list = [], []
    covered_classes: set[int] = set()
    for row_t, row_p in zip(y_t, y_p, strict=False):
        r3_list.append(recall_at_k(row_t, row_p, 3))
        r5_list.append(recall_at_k(row_t, row_p, 5))
        top_idx = np.argsort(-row_p)[:top_k_coverage_k]
        covered_classes.update(int(i) for i in top_idx)

    top_k_coverage = len(covered_classes) / max(1, y_t.shape[1])

    out: dict[str, Any] = {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_ap": round(mean_ap, 4),
        "recall_at_3": round(float(np.mean(r3_list)), 4) if r3_list else 0.0,
        "recall_at_5": round(float(np.mean(r5_list)), 4) if r5_list else 0.0,
        "top_k_coverage": round(float(top_k_coverage), 4),
    }
    if per_class_summary:
        out["per_class_metrics"] = per_class_summary
    return out
