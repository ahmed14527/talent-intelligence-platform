"""Dataset Adapter interface and lineage metadata contracts.

Allows seamless integration of external public/licensed datasets (ESCO, O*NET,
public resume/job corpora) alongside the transparent synthetic generator.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

STANDARD_DATA_ORIGINS: tuple[str, ...] = (
    "synthetic",
    "public_licensed",
    "consented_real_world",
    "internal_annotated",
)
# Legacy origin labels kept solely for backward-compatible reading of historical artifacts.
LEGACY_REAL_ORIGINS: tuple[str, ...] = ("real_public", "proprietary")
VALID_DATA_ORIGINS: tuple[str, ...] = STANDARD_DATA_ORIGINS + LEGACY_REAL_ORIGINS
TRUSTED_REAL_DATA_ORIGINS: frozenset[str] = frozenset(
    {"public_licensed", "consented_real_world", "internal_annotated", "real_public", "proprietary"}
)


def validate_data_origin(origin: str) -> str:
    """Validate that a dataset origin label belongs to the trusted taxonomy."""
    norm = str(origin).strip().lower()
    if norm not in VALID_DATA_ORIGINS:
        raise ValueError(
            f"Unsupported data_origin '{origin}'. Must be one of {STANDARD_DATA_ORIGINS}."
        )
    return norm


@dataclass(frozen=True)
class DatasetMetadata:
    """Explicit lineage, licensing, and quality metadata for every dataset."""

    name: str
    version: str
    source: str
    license: str
    data_origin: str  # "synthetic" | "public_licensed" | "consented_real_world" | "internal_annotated"
    collection_date: str
    label_definition: str
    known_limitations: list[str]
    record_counts: dict[str, int] = field(default_factory=dict)
    checksum_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetBundle:
    """Standardized multi-table dataset bundle produced by any DatasetAdapter."""

    candidates: pd.DataFrame
    jobs: pd.DataFrame
    pairs: pd.DataFrame  # candidate_id, job_id, relevance_grade (0-3), is_match (0/1), split
    career_transitions: pd.DataFrame  # candidate_id, current_role, target_roles (list[str]), split
    metadata: DatasetMetadata


class DatasetAdapter(ABC):
    """Contract for ingesting talent datasets from any external or local source."""

    @abstractmethod
    def load(self) -> DatasetBundle:
        """Load raw data into normalized DataFrames + DatasetMetadata."""


class PublicCSVDatasetAdapter(DatasetAdapter):
    """Adapter for ingesting externally sourced public CSV/JSONL resume & job datasets.

    Expects a directory containing `candidates.csv`, `jobs.csv`, and `pairs.csv`
    (plus optional `career_transitions.csv` and `dataset_card.json`).
    """

    def __init__(self, root_dir: Path | str, *, source: str = "external_csv", license_name: str = "verify_upstream") -> None:
        self.root_dir = Path(root_dir)
        self.source = source
        self.license_name = license_name

    def load(self) -> DatasetBundle:
        candidates_path = self.root_dir / "candidates.csv"
        jobs_path = self.root_dir / "jobs.csv"
        pairs_path = self.root_dir / "pairs.csv"
        for p in (candidates_path, jobs_path, pairs_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Required dataset file missing: {p}. "
                    "Provide licensed public CSV exports or use SyntheticTalentAdapter for local development."
                )

        candidates = pd.read_csv(candidates_path)
        jobs = pd.read_csv(jobs_path)
        pairs = pd.read_csv(pairs_path)
        transitions_path = self.root_dir / "career_transitions.csv"
        if transitions_path.exists():
            transitions = pd.read_csv(transitions_path)
        else:
            transitions = pd.DataFrame(
                columns=["candidate_id", "current_role", "skills", "years_experience", "education_level", "target_roles", "split"]
            )

        checksum = compute_bundle_checksum([candidates_path, jobs_path, pairs_path])
        metadata = DatasetMetadata(
            name=self.root_dir.name,
            version=f"public-{checksum[:10]}",
            source=self.source,
            license=self.license_name,
            data_origin="real_public",
            collection_date=datetime.now(UTC).date().isoformat(),
            label_definition="Imported from upstream pairs.csv (verify label provenance in source dataset card).",
            known_limitations=[
                "Subject to upstream dataset sampling bias and label quality.",
                "Must be audited for demographic fairness prior to production hiring decisions.",
            ],
            record_counts={
                "candidates": len(candidates),
                "jobs": len(jobs),
                "pairs": len(pairs),
                "career_transitions": len(transitions),
            },
            checksum_sha256=checksum,
        )
        return DatasetBundle(
            candidates=candidates,
            jobs=jobs,
            pairs=pairs,
            career_transitions=transitions,
            metadata=metadata,
        )


def compute_bundle_checksum(paths: list[Path]) -> str:
    """Compute deterministic SHA-256 over ordered dataset files."""
    hasher = hashlib.sha256()
    for p in sorted(paths, key=lambda item: item.name):
        if p.exists():
            hasher.update(p.name.encode("utf-8"))
            hasher.update(p.read_bytes())
    return hasher.hexdigest()


def compute_dataframe_checksum(dfs: dict[str, pd.DataFrame]) -> str:
    """Compute deterministic SHA-256 over in-memory DataFrames."""
    hasher = hashlib.sha256()
    for name in sorted(dfs.keys()):
        hasher.update(name.encode("utf-8"))
        csv_bytes = dfs[name].to_csv(index=False).encode("utf-8")
        hasher.update(csv_bytes)
    return hasher.hexdigest()


def save_dataset_metadata(metadata: DatasetMetadata, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata.to_dict(), indent=2), encoding="utf-8")
