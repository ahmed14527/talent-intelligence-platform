"""Strict entity-aware dataset splitting, versioned split manifests, and fail-closed leakage gates.

Addresses F-03 by replacing single-axis splitting with explicit, verified evaluation tracks:
1. `candidate_disjoint`: Zero candidate_id overlap across train/val/test (unseen-candidate track).
2. `job_disjoint`: Zero job_id overlap across train/val/test (unseen-job track).
3. `strict_cold_start`: Zero candidate_id AND zero job_id overlap (unseen-candidate + unseen-job).
4. `temporal`: Chronological split when real timestamps exist (marked NOT AVAILABLE for synthetic).

All training and evaluation pipelines MUST execute `assert_split_integrity()` before fitting
any tokenizer, scaler, or model weights. Violations raise `DataLeakageError` (fail closed).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ml.datasets.base import DatasetBundle, compute_dataframe_checksum
from ml.training.utils import get_git_revision

SplitStrategy = Literal["candidate_disjoint", "job_disjoint", "strict_cold_start", "temporal"]

VALID_SPLIT_STRATEGIES: tuple[SplitStrategy, ...] = (
    "candidate_disjoint",
    "job_disjoint",
    "strict_cold_start",
    "temporal",
)


class DataLeakageError(ValueError):
    """Raised when a split invariant or leakage check fails (fail closed)."""


def _hash_id_list(ids: list[str]) -> str:
    payload = "\n".join(sorted(ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _partition_ids(
    ids: list[str],
    *,
    seed: int,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, set[str]]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    unique_sorted = sorted(set(ids))
    if len(unique_sorted) < 3:
        raise ValueError(f"Need at least 3 unique entities to split into train/val/test, got {len(unique_sorted)}")

    rng = random.Random(seed)
    shuffled = list(unique_sorted)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(ratios[0] * n)))
    n_val = max(1, int(round(ratios[1] * n)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    return {
        "train": set(shuffled[:n_train]),
        "val": set(shuffled[n_train : n_train + n_val]),
        "test": set(shuffled[n_train + n_val :]),
    }


@dataclass(frozen=True)
class SplitManifest:
    """Immutable, versioned record of dataset split membership and leakage verification."""

    dataset_id: str
    dataset_version: str
    data_origin: str
    seed: int
    split_strategy: str
    ratios: tuple[float, float, float]
    candidate_counts: dict[str, int]
    job_counts: dict[str, int]
    pair_counts: dict[str, int]
    transition_counts: dict[str, int]
    discarded_cross_block_pairs: int
    overlap_report: dict[str, int]
    duplicate_counts: dict[str, int]
    ranking_query_audit: dict[str, dict[str, Any]]
    sample_id_fingerprints: dict[str, str]
    train_candidate_ids: list[str]
    val_candidate_ids: list[str]
    test_candidate_ids: list[str]
    train_job_ids: list[str]
    val_job_ids: list[str]
    test_job_ids: list[str]
    dataset_fingerprint_sha256: str
    split_fingerprint_sha256: str
    temporal_validation_status: str
    created_at: str
    git_revision: str
    leakage_checks_passed: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fail-Closed Automated Leakage Gates
# ---------------------------------------------------------------------------
def assert_no_duplicate_samples(
    candidates: pd.DataFrame,
    jobs: pd.DataFrame,
    pairs: pd.DataFrame,
    transitions: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Fail closed if duplicate primary keys or duplicate (candidate_id, job_id) pairs exist."""
    dup_cands = int(candidates.duplicated(subset=["candidate_id"]).sum())
    dup_jobs = int(jobs.duplicated(subset=["job_id"]).sum())
    dup_pairs = int(pairs.duplicated(subset=["candidate_id", "job_id"]).sum())
    dup_trans = int(transitions.duplicated(subset=["candidate_id"]).sum()) if transitions is not None and len(transitions) else 0

    if dup_cands or dup_jobs or dup_pairs or dup_trans:
        raise DataLeakageError(
            "Duplicate records detected: "
            f"candidates={dup_cands}, jobs={dup_jobs}, pairs={dup_pairs}, transitions={dup_trans}"
        )
    return {
        "duplicate_candidates": dup_cands,
        "duplicate_jobs": dup_jobs,
        "duplicate_pairs": dup_pairs,
        "duplicate_transitions": dup_trans,
    }


def assert_no_pair_overlap(pairs: pd.DataFrame) -> dict[str, int]:
    """Fail closed if any (candidate_id, job_id) pair appears in more than one split."""
    if len(pairs) == 0:
        return {"train_val": 0, "train_test": 0, "val_test": 0}
    by_split: dict[str, set[tuple[str, str]]] = {}
    for sp in ("train", "val", "test"):
        sub = pairs[pairs["split"] == sp]
        by_split[sp] = set(zip(sub["candidate_id"].astype(str), sub["job_id"].astype(str), strict=False))

    ov_tv = len(by_split["train"] & by_split["val"])
    ov_tt = len(by_split["train"] & by_split["test"])
    ov_vt = len(by_split["val"] & by_split["test"])
    if ov_tv or ov_tt or ov_vt:
        raise DataLeakageError(
            f"Pair overlap detected across splits: train&val={ov_tv}, train&test={ov_tt}, val&test={ov_vt}"
        )
    return {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt}


def assert_no_candidate_overlap(
    pairs: pd.DataFrame,
    transitions: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Fail closed if any candidate_id appears in more than one split across pairs or transitions."""
    by_split: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        c_pairs = set(pairs.loc[pairs["split"] == sp, "candidate_id"].astype(str))
        by_split[sp] = c_pairs

    ov_tv = len(by_split["train"] & by_split["val"])
    ov_tt = len(by_split["train"] & by_split["test"])
    ov_vt = len(by_split["val"] & by_split["test"])
    if ov_tv or ov_tt or ov_vt:
        raise DataLeakageError(
            f"Candidate ID leakage detected across pair splits: "
            f"train&val={ov_tv}, train&test={ov_tt}, val&test={ov_vt}"
        )

    trans_overlap = 0
    if transitions is not None and len(transitions):
        t_splits: dict[str, set[str]] = {
            sp: set(transitions.loc[transitions["split"] == sp, "candidate_id"].astype(str))
            for sp in ("train", "val", "test")
        }
        t_tv = len(t_splits["train"] & t_splits["val"])
        t_tt = len(t_splits["train"] & t_splits["test"])
        t_vt = len(t_splits["val"] & t_splits["test"])
        trans_overlap = t_tv + t_tt + t_vt
        if trans_overlap > 0:
            raise DataLeakageError(
                f"Candidate ID leakage detected in career_transitions splits: "
                f"train&val={t_tv}, train&test={t_tt}, val&test={t_vt}"
            )

        # Also verify transitions candidate partition does not contradict pair candidate partition
        for sp in ("train", "val", "test"):
            for other in ("train", "val", "test"):
                if sp != other:
                    cross = len(t_splits[sp] & by_split[other])
                    if cross > 0:
                        raise DataLeakageError(
                            f"Cross-table candidate split mismatch: {cross} candidates are in "
                            f"transitions[{sp}] but pairs[{other}]."
                        )

    return {
        "pairs_cand_train_val": ov_tv,
        "pairs_cand_train_test": ov_tt,
        "pairs_cand_val_test": ov_vt,
        "transitions_cand_overlap": trans_overlap,
    }


def assert_no_job_overlap(pairs: pd.DataFrame) -> dict[str, int]:
    """Fail closed if any job_id appears in more than one split."""
    by_split = {
        sp: set(pairs.loc[pairs["split"] == sp, "job_id"].astype(str))
        for sp in ("train", "val", "test")
    }
    ov_tv = len(by_split["train"] & by_split["val"])
    ov_tt = len(by_split["train"] & by_split["test"])
    ov_vt = len(by_split["val"] & by_split["test"])
    if ov_tv or ov_tt or ov_vt:
        raise DataLeakageError(
            f"Job ID leakage detected across splits: "
            f"train&val={ov_tv}, train&test={ov_tt}, val&test={ov_vt}"
        )
    return {
        "pairs_job_train_val": ov_tv,
        "pairs_job_train_test": ov_tt,
        "pairs_job_val_test": ov_vt,
    }


def assert_valid_ranking_groups(
    pairs: pd.DataFrame,
    *,
    min_candidates_per_group: int = 2,
    positive_threshold: int = 2,
    require_non_empty_splits: bool = True,
) -> dict[str, dict[str, Any]]:
    """Audit ranking query groups per split and fail closed if no evaluable groups exist.

    Reports exact total, evaluable (>= min_candidates_per_group AND >= 1 positive),
    and excluded group counts with explicit exclusion reasons.
    """
    audit: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        sub = pairs[pairs["split"] == sp]
        total_groups = 0
        evaluable_groups = 0
        excluded_too_small = 0
        excluded_no_positive = 0
        group_sizes: list[int] = []

        for _jid, grp in sub.groupby("job_id"):
            total_groups += 1
            sz = len(grp)
            group_sizes.append(sz)
            has_pos = bool((grp["relevance_grade"] >= positive_threshold).any())
            if sz < min_candidates_per_group:
                excluded_too_small += 1
            elif not has_pos:
                excluded_no_positive += 1
            else:
                evaluable_groups += 1

        audit[sp] = {
            "total_job_groups": total_groups,
            "evaluable_job_groups": evaluable_groups,
            "excluded_too_small": excluded_too_small,
            "excluded_no_positive": excluded_no_positive,
            "mean_group_size": round(sum(group_sizes) / len(group_sizes), 2) if group_sizes else 0.0,
            "min_group_size": min(group_sizes) if group_sizes else 0,
            "max_group_size": max(group_sizes) if group_sizes else 0,
        }
        if require_non_empty_splits and total_groups == 0:
            raise DataLeakageError(f"Ranking split '{sp}' contains zero job groups.")
    return audit


def assert_split_integrity(
    bundle: DatasetBundle,
    split_strategy: SplitStrategy,
    *,
    timestamp_col: str = "created_at",
) -> dict[str, Any]:
    """Run all mandatory fail-closed leakage and integrity gates for a DatasetBundle."""
    if split_strategy not in VALID_SPLIT_STRATEGIES:
        raise DataLeakageError(f"Unknown split_strategy '{split_strategy}'.")

    dup_report = assert_no_duplicate_samples(
        bundle.candidates, bundle.jobs, bundle.pairs, bundle.career_transitions
    )
    pair_overlap = assert_no_pair_overlap(bundle.pairs)

    # Referential integrity
    cand_set = set(bundle.candidates["candidate_id"].astype(str))
    job_set = set(bundle.jobs["job_id"].astype(str))
    missing_c = set(bundle.pairs["candidate_id"].astype(str)) - cand_set
    missing_j = set(bundle.pairs["job_id"].astype(str)) - job_set
    if missing_c or missing_j:
        raise DataLeakageError(
            f"Referential integrity violation: missing_candidates={len(missing_c)}, missing_jobs={len(missing_j)}"
        )

    # Ensure all three partitions exist for pairs
    present_splits = set(bundle.pairs["split"].unique())
    if present_splits != {"train", "val", "test"}:
        raise DataLeakageError(f"Expected train/val/test splits in pairs, found {sorted(present_splits)}")

    # Career transitions must ALWAYS be candidate-disjoint regardless of pair split strategy
    if len(bundle.career_transitions):
        t_splits = {
            sp: set(bundle.career_transitions.loc[bundle.career_transitions["split"] == sp, "candidate_id"].astype(str))
            for sp in ("train", "val", "test")
        }
        t_ov = (
            len(t_splits["train"] & t_splits["val"])
            + len(t_splits["train"] & t_splits["test"])
            + len(t_splits["val"] & t_splits["test"])
        )
        if t_ov > 0:
            raise DataLeakageError(f"Candidate overlap detected in career_transitions: {t_ov}")

    cand_overlap_counts = _compute_overlap_counts(bundle.pairs, "candidate_id")
    job_overlap_counts = _compute_overlap_counts(bundle.pairs, "job_id")

    if split_strategy == "candidate_disjoint":
        assert_no_candidate_overlap(bundle.pairs, bundle.career_transitions)
    elif split_strategy == "job_disjoint":
        assert_no_job_overlap(bundle.pairs)
    elif split_strategy == "strict_cold_start":
        assert_no_candidate_overlap(bundle.pairs, bundle.career_transitions)
        assert_no_job_overlap(bundle.pairs)
    elif split_strategy == "temporal":
        if timestamp_col not in bundle.pairs.columns:
            raise DataLeakageError(
                f"Temporal split requested, but timestamp column '{timestamp_col}' is missing."
            )
        tr_max = pd.to_datetime(bundle.pairs.loc[bundle.pairs["split"] == "train", timestamp_col]).max()
        va_min = pd.to_datetime(bundle.pairs.loc[bundle.pairs["split"] == "val", timestamp_col]).min()
        va_max = pd.to_datetime(bundle.pairs.loc[bundle.pairs["split"] == "val", timestamp_col]).max()
        te_min = pd.to_datetime(bundle.pairs.loc[bundle.pairs["split"] == "test", timestamp_col]).min()
        if not (tr_max <= va_min and va_max <= te_min):
            raise DataLeakageError(
                f"Chronological ordering violated: train_max={tr_max}, val=[{va_min}, {va_max}], test_min={te_min}"
            )

    ranking_audit = assert_valid_ranking_groups(bundle.pairs, require_non_empty_splits=True)
    return {
        "duplicate_counts": dup_report,
        "pair_overlap": pair_overlap,
        "candidate_overlap": cand_overlap_counts,
        "job_overlap": job_overlap_counts,
        "ranking_query_audit": ranking_audit,
    }


def _compute_overlap_counts(pairs: pd.DataFrame, col: str) -> dict[str, int]:
    by_sp = {
        sp: set(pairs.loc[pairs["split"] == sp, col].astype(str))
        for sp in ("train", "val", "test")
    }
    return {
        "train_val": len(by_sp["train"] & by_sp["val"]),
        "train_test": len(by_sp["train"] & by_sp["test"]),
        "val_test": len(by_sp["val"] & by_sp["test"]),
    }


# ---------------------------------------------------------------------------
# Strict Split Builders
# ---------------------------------------------------------------------------
def apply_split_strategy(
    bundle: DatasetBundle,
    *,
    split_strategy: SplitStrategy,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    timestamp_col: str = "created_at",
) -> tuple[DatasetBundle, SplitManifest]:
    """Apply an entity-aware split strategy and return a verified (DatasetBundle, SplitManifest)."""
    cands = bundle.candidates.copy()
    jobs = bundle.jobs.copy()
    pairs = bundle.pairs.copy()
    transitions = bundle.career_transitions.copy()

    discarded_pairs = 0
    notes: list[str] = []
    temporal_status = "NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS"

    all_cand_ids = cands["candidate_id"].astype(str).tolist()
    all_job_ids = jobs["job_id"].astype(str).tolist()

    if split_strategy == "candidate_disjoint":
        cand_parts = _partition_ids(all_cand_ids, seed=seed, ratios=ratios)
        cand_to_split = {cid: sp for sp, s in cand_parts.items() for cid in s}
        cands["split"] = cands["candidate_id"].astype(str).map(cand_to_split)
        pairs["split"] = pairs["candidate_id"].astype(str).map(cand_to_split)
        if len(transitions):
            transitions["split"] = transitions["candidate_id"].astype(str).map(cand_to_split)
        notes.append(
            "Candidate-disjoint track: zero candidate_id overlap across train/val/test; "
            "jobs may overlap across partitions to test unseen candidates against existing jobs."
        )

    elif split_strategy == "job_disjoint":
        job_parts = _partition_ids(all_job_ids, seed=seed, ratios=ratios)
        job_to_split = {jid: sp for sp, s in job_parts.items() for jid in s}
        jobs["split"] = jobs["job_id"].astype(str).map(job_to_split)
        pairs["split"] = pairs["job_id"].astype(str).map(job_to_split)
        # Career transitions remain strictly candidate-disjoint
        cand_parts = _partition_ids(all_cand_ids, seed=seed, ratios=ratios)
        cand_to_split = {cid: sp for sp, s in cand_parts.items() for cid in s}
        if len(transitions):
            transitions["split"] = transitions["candidate_id"].astype(str).map(cand_to_split)
        notes.append(
            "Job-disjoint track: zero job_id overlap across train/val/test; "
            "candidate overlap is permitted for unseen-job evaluation only."
        )

    elif split_strategy == "strict_cold_start":
        cand_parts = _partition_ids(all_cand_ids, seed=seed, ratios=ratios)
        job_parts = _partition_ids(all_job_ids, seed=seed + 1009, ratios=ratios)
        cand_to_split = {cid: sp for sp, s in cand_parts.items() for cid in s}
        job_to_split = {jid: sp for sp, s in job_parts.items() for jid in s}
        cands["split"] = cands["candidate_id"].astype(str).map(cand_to_split)
        jobs["split"] = jobs["job_id"].astype(str).map(job_to_split)

        c_sp = pairs["candidate_id"].astype(str).map(cand_to_split)
        j_sp = pairs["job_id"].astype(str).map(job_to_split)
        block_mask = c_sp == j_sp
        discarded_pairs = int((~block_mask).sum())
        pairs = pairs.loc[block_mask].copy().reset_index(drop=True)
        pairs["split"] = pairs["candidate_id"].astype(str).map(cand_to_split)
        if len(transitions):
            transitions["split"] = transitions["candidate_id"].astype(str).map(cand_to_split)
        notes.append(
            f"Strict cold-start track: zero candidate_id AND zero job_id overlap across splits. "
            f"{discarded_pairs} cross-block pairs excluded to enforce strict two-sided entity isolation."
        )

    elif split_strategy == "temporal":
        if timestamp_col not in pairs.columns:
            raise DataLeakageError(
                f"Temporal split unavailable: column '{timestamp_col}' not present. "
                "Do not fabricate timestamps for synthetic data."
            )
        ordered = pairs.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)
        n = len(ordered)
        i1 = max(1, int(round(ratios[0] * n)))
        i2 = max(i1 + 1, int(round((ratios[0] + ratios[1]) * n)))
        ordered["split"] = "test"
        ordered.loc[: i1 - 1, "split"] = "train"
        ordered.loc[i1 : i2 - 1, "split"] = "val"
        pairs = ordered
        temporal_status = f"VERIFIED_CHRONOLOGICAL:{timestamp_col}"
        notes.append(f"Chronological split ordered by '{timestamp_col}'.")
    else:
        raise DataLeakageError(f"Unsupported split_strategy: {split_strategy}")

    new_bundle = DatasetBundle(
        candidates=cands.reset_index(drop=True),
        jobs=jobs.reset_index(drop=True),
        pairs=pairs.reset_index(drop=True),
        career_transitions=transitions.reset_index(drop=True),
        metadata=bundle.metadata,
    )

    # Mandatory fail-closed verification
    audit = assert_split_integrity(new_bundle, split_strategy, timestamp_col=timestamp_col)

    train_c = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "train", "candidate_id"].astype(str).unique().tolist())
    val_c = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "val", "candidate_id"].astype(str).unique().tolist())
    test_c = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "test", "candidate_id"].astype(str).unique().tolist())
    train_j = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "train", "job_id"].astype(str).unique().tolist())
    val_j = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "val", "job_id"].astype(str).unique().tolist())
    test_j = sorted(new_bundle.pairs.loc[new_bundle.pairs["split"] == "test", "job_id"].astype(str).unique().tolist())

    pair_ids_by_split = {
        sp: [
            f"{c}::{j}"
            for c, j in zip(
                new_bundle.pairs.loc[new_bundle.pairs["split"] == sp, "candidate_id"].astype(str),
                new_bundle.pairs.loc[new_bundle.pairs["split"] == sp, "job_id"].astype(str),
                strict=False,
            )
        ]
        for sp in ("train", "val", "test")
    }

    sample_fps = {
        "train_pairs_sha256": _hash_id_list(pair_ids_by_split["train"]),
        "val_pairs_sha256": _hash_id_list(pair_ids_by_split["val"]),
        "test_pairs_sha256": _hash_id_list(pair_ids_by_split["test"]),
        "train_candidates_sha256": _hash_id_list(train_c),
        "val_candidates_sha256": _hash_id_list(val_c),
        "test_candidates_sha256": _hash_id_list(test_c),
        "train_jobs_sha256": _hash_id_list(train_j),
        "val_jobs_sha256": _hash_id_list(val_j),
        "test_jobs_sha256": _hash_id_list(test_j),
    }

    split_fp = compute_dataframe_checksum(
        {
            "pairs": new_bundle.pairs[["candidate_id", "job_id", "split"]],
            "career_transitions": new_bundle.career_transitions[["candidate_id", "split"]]
            if len(new_bundle.career_transitions)
            else pd.DataFrame(columns=["candidate_id", "split"]),
        }
    )

    overlap_flat = {
        "candidate_train_val": audit["candidate_overlap"]["train_val"],
        "candidate_train_test": audit["candidate_overlap"]["train_test"],
        "candidate_val_test": audit["candidate_overlap"]["val_test"],
        "job_train_val": audit["job_overlap"]["train_val"],
        "job_train_test": audit["job_overlap"]["train_test"],
        "job_val_test": audit["job_overlap"]["val_test"],
        "pair_train_val": audit["pair_overlap"]["train_val"],
        "pair_train_test": audit["pair_overlap"]["train_test"],
        "pair_val_test": audit["pair_overlap"]["val_test"],
    }

    manifest = SplitManifest(
        dataset_id=bundle.metadata.name,
        dataset_version=bundle.metadata.version,
        data_origin=bundle.metadata.data_origin,
        seed=seed,
        split_strategy=split_strategy,
        ratios=ratios,
        candidate_counts={"train": len(train_c), "val": len(val_c), "test": len(test_c)},
        job_counts={"train": len(train_j), "val": len(val_j), "test": len(test_j)},
        pair_counts={sp: len(pair_ids_by_split[sp]) for sp in ("train", "val", "test")},
        transition_counts={
            sp: int((new_bundle.career_transitions["split"] == sp).sum())
            if len(new_bundle.career_transitions)
            else 0
            for sp in ("train", "val", "test")
        },
        discarded_cross_block_pairs=discarded_pairs,
        overlap_report=overlap_flat,
        duplicate_counts=audit["duplicate_counts"],
        ranking_query_audit=audit["ranking_query_audit"],
        sample_id_fingerprints=sample_fps,
        train_candidate_ids=train_c,
        val_candidate_ids=val_c,
        test_candidate_ids=test_c,
        train_job_ids=train_j,
        val_job_ids=val_j,
        test_job_ids=test_j,
        dataset_fingerprint_sha256=bundle.metadata.checksum_sha256,
        split_fingerprint_sha256=split_fp,
        temporal_validation_status=temporal_status,
        created_at=datetime.now(UTC).isoformat(),
        git_revision=get_git_revision(),
        leakage_checks_passed=True,
        notes=notes,
    )
    return new_bundle, manifest
