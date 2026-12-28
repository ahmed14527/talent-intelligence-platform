"""Pandera schema validation and data quality checks for talent datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from ml.datasets.base import VALID_DATA_ORIGINS
from ml.datasets.splits import (
    DataLeakageError,
    SplitStrategy,
    assert_no_candidate_overlap,
    assert_no_duplicate_samples,
    assert_no_job_overlap,
    assert_no_pair_overlap,
)

CANDIDATES_SCHEMA = DataFrameSchema(
    {
        "candidate_id": Column(str, nullable=False, unique=True),
        "current_role_category": Column(str, nullable=False),
        "current_role": Column(str, nullable=False),
        "years_experience": Column(float, checks=[Check.ge(0.0), Check.le(60.0)], nullable=False, coerce=True),
        "education_level": Column(str, nullable=False),
        "skills": Column(str, nullable=False),
        "summary": Column(str, nullable=False),
        "data_origin": Column(str, checks=Check.isin(list(VALID_DATA_ORIGINS)), nullable=False),
    },
    strict=False,
)

JOBS_SCHEMA = DataFrameSchema(
    {
        "job_id": Column(str, nullable=False, unique=True),
        "role_category": Column(str, nullable=False),
        "title": Column(str, nullable=False),
        "min_experience_years": Column(float, checks=[Check.ge(0.0), Check.le(40.0)], nullable=False, coerce=True),
        "required_skills": Column(str, nullable=False),
        "preferred_skills": Column(str, nullable=False),
        "description": Column(str, nullable=False),
        "split": Column(str, checks=Check.isin(["train", "val", "test"]), nullable=False),
        "data_origin": Column(str, checks=Check.isin(list(VALID_DATA_ORIGINS)), nullable=False),
    },
    strict=False,
)

PAIRS_SCHEMA = DataFrameSchema(
    {
        "candidate_id": Column(str, nullable=False),
        "job_id": Column(str, nullable=False),
        "relevance_grade": Column(int, checks=Check.isin([0, 1, 2, 3]), nullable=False, coerce=True),
        "is_match": Column(int, checks=Check.isin([0, 1]), nullable=False, coerce=True),
        "split": Column(str, checks=Check.isin(["train", "val", "test"]), nullable=False),
    },
    strict=False,
)

TRANSITIONS_SCHEMA = DataFrameSchema(
    {
        "candidate_id": Column(str, nullable=False, unique=True),
        "current_role_category": Column(str, nullable=False),
        "skills": Column(str, nullable=False),
        "years_experience": Column(float, checks=Check.ge(0.0), nullable=False, coerce=True),
        "target_roles": Column(str, nullable=False),
        "split": Column(str, checks=Check.isin(["train", "val", "test"]), nullable=False),
    },
    strict=False,
)


@dataclass
class DataQualityReport:
    valid: bool
    errors: list[str]
    statistics: dict[str, Any]


def validate_dataset_bundle(
    candidates: pd.DataFrame,
    jobs: pd.DataFrame,
    pairs: pd.DataFrame,
    transitions: pd.DataFrame,
    *,
    split_strategy: SplitStrategy = "job_disjoint",
) -> DataQualityReport:
    """Validate schemas, referential integrity, split leakage, and label balance."""
    errors: list[str] = []
    for name, schema, df in (
        ("candidates", CANDIDATES_SCHEMA, candidates),
        ("jobs", JOBS_SCHEMA, jobs),
        ("pairs", PAIRS_SCHEMA, pairs),
        ("career_transitions", TRANSITIONS_SCHEMA, transitions),
    ):
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as exc:
            errors.append(f"{name}: {exc.failure_cases.head(5).to_dict(orient='records')}")

    # Referential integrity
    cand_ids = set(candidates["candidate_id"])
    job_ids = set(jobs["job_id"])
    missing_cands = set(pairs["candidate_id"]) - cand_ids
    missing_jobs = set(pairs["job_id"]) - job_ids
    if missing_cands:
        errors.append(f"pairs references {len(missing_cands)} unknown candidate_ids")
    if missing_jobs:
        errors.append(f"pairs references {len(missing_jobs)} unknown job_ids")

    # Strategy-aware leakage gates
    try:
        assert_no_duplicate_samples(candidates, jobs, pairs, transitions)
        assert_no_pair_overlap(pairs)
        if split_strategy == "candidate_disjoint":
            assert_no_candidate_overlap(pairs, transitions)
        elif split_strategy == "job_disjoint":
            assert_no_job_overlap(pairs)
        elif split_strategy == "strict_cold_start":
            assert_no_candidate_overlap(pairs, transitions)
            assert_no_job_overlap(pairs)
    except DataLeakageError as exc:
        errors.append(f"Data leakage detected ({split_strategy}): {exc}")

    cand_by_split = {
        sp: set(pairs.loc[pairs["split"] == sp, "candidate_id"].astype(str))
        for sp in ("train", "val", "test")
    }
    job_by_split = {
        sp: set(pairs.loc[pairs["split"] == sp, "job_id"].astype(str))
        for sp in ("train", "val", "test")
    }

    stats = {
        "split_strategy": split_strategy,
        "candidates_count": int(len(candidates)),
        "jobs_count": int(len(jobs)),
        "pairs_count": int(len(pairs)),
        "transitions_count": int(len(transitions)),
        "positive_match_rate": round(float(pairs["is_match"].mean()), 4) if len(pairs) else 0.0,
        "split_pair_counts": pairs["split"].value_counts().to_dict() if len(pairs) else {},
        "grade_distribution": pairs["relevance_grade"].value_counts().sort_index().to_dict() if len(pairs) else {},
        "candidate_train_test_overlap": len(cand_by_split["train"] & cand_by_split["test"]),
        "job_train_test_overlap": len(job_by_split["train"] & job_by_split["test"]),
        "null_cells_total": int(
            candidates.isna().sum().sum()
            + jobs.isna().sum().sum()
            + pairs.isna().sum().sum()
            + transitions.isna().sum().sum()
        ),
    }
    return DataQualityReport(valid=len(errors) == 0, errors=errors, statistics=stats)
