"""Pandera schema validation and data quality checks for talent datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

CANDIDATES_SCHEMA = DataFrameSchema(
    {
        "candidate_id": Column(str, nullable=False, unique=True),
        "current_role_category": Column(str, nullable=False),
        "current_role": Column(str, nullable=False),
        "years_experience": Column(float, checks=[Check.ge(0.0), Check.le(60.0)], nullable=False, coerce=True),
        "education_level": Column(str, nullable=False),
        "skills": Column(str, nullable=False),
        "summary": Column(str, nullable=False),
        "data_origin": Column(str, checks=Check.isin(["synthetic", "real_public", "proprietary"]), nullable=False),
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
        "data_origin": Column(str, checks=Check.isin(["synthetic", "real_public", "proprietary"]), nullable=False),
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

    # Data leakage check: no job_id may span multiple splits
    job_split_counts = pairs.groupby("job_id")["split"].nunique()
    leaked_jobs = job_split_counts[job_split_counts > 1]
    if len(leaked_jobs) > 0:
        errors.append(f"Data leakage detected: {len(leaked_jobs)} job_ids appear in multiple splits")

    stats = {
        "candidates_count": int(len(candidates)),
        "jobs_count": int(len(jobs)),
        "pairs_count": int(len(pairs)),
        "transitions_count": int(len(transitions)),
        "positive_match_rate": round(float(pairs["is_match"].mean()), 4) if len(pairs) else 0.0,
        "split_pair_counts": pairs["split"].value_counts().to_dict() if len(pairs) else {},
        "grade_distribution": pairs["relevance_grade"].value_counts().sort_index().to_dict() if len(pairs) else {},
        "null_cells_total": int(
            candidates.isna().sum().sum()
            + jobs.isna().sum().sum()
            + pairs.isna().sum().sum()
            + transitions.isna().sum().sum()
        ),
    }
    return DataQualityReport(valid=len(errors) == 0, errors=errors, statistics=stats)
