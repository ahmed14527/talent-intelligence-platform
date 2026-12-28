"""End-to-end reproducible data engineering pipeline (ingest -> clean -> deduplicate -> validate -> save)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.datasets.base import DatasetAdapter, DatasetBundle, save_dataset_metadata
from ml.datasets.splits import SplitManifest, SplitStrategy, apply_split_strategy
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.datasets.taxonomy import get_taxonomy
from ml.datasets.validation import DataQualityReport, validate_dataset_bundle
from ml.preprocessing.text import normalize_text


def clean_and_deduplicate(bundle: DatasetBundle) -> DatasetBundle:
    """Clean text, normalize skills via taxonomy, handle missing values, and deduplicate."""
    taxonomy = get_taxonomy()

    cands = bundle.candidates.drop_duplicates(subset=["candidate_id"]).copy()
    cands["summary"] = cands["summary"].fillna("").astype(str).map(normalize_text)
    cands["current_role"] = cands["current_role"].fillna("Unknown Role").astype(str).map(normalize_text)
    cands["years_experience"] = pd.to_numeric(cands["years_experience"], errors="coerce").fillna(0.0).clip(0.0, 60.0)

    def _norm_skill_json(val: str) -> str:
        raw_list = json.loads(val) if isinstance(val, str) and val.startswith("[") else str(val).split(",")
        normalized = sorted({taxonomy.normalize_skill(s)[0] for s in raw_list if str(s).strip()})
        return json.dumps(normalized)

    cands["skills"] = cands["skills"].map(_norm_skill_json)

    jobs = bundle.jobs.drop_duplicates(subset=["job_id"]).copy()
    jobs["description"] = jobs["description"].fillna("").astype(str).map(normalize_text)
    jobs["responsibilities"] = jobs["responsibilities"].fillna("").astype(str).map(normalize_text)
    jobs["title"] = jobs["title"].fillna("Untitled Role").astype(str).map(normalize_text)
    jobs["min_experience_years"] = pd.to_numeric(jobs["min_experience_years"], errors="coerce").fillna(0.0).clip(0.0, 40.0)
    jobs["required_skills"] = jobs["required_skills"].map(_norm_skill_json)
    jobs["preferred_skills"] = jobs["preferred_skills"].map(_norm_skill_json)

    pairs = bundle.pairs.drop_duplicates(subset=["candidate_id", "job_id"]).copy()
    transitions = bundle.career_transitions.drop_duplicates(subset=["candidate_id"]).copy()
    if len(transitions):
        transitions["skills"] = transitions["skills"].map(_norm_skill_json)

    return DatasetBundle(
        candidates=cands.reset_index(drop=True),
        jobs=jobs.reset_index(drop=True),
        pairs=pairs.reset_index(drop=True),
        career_transitions=transitions.reset_index(drop=True),
        metadata=bundle.metadata,
    )


def run_data_pipeline(
    output_dir: Path | str,
    adapter: DatasetAdapter | None = None,
    seed: int = 42,
    split_strategy: SplitStrategy | None = None,
) -> tuple[DatasetBundle, DataQualityReport]:
    """Execute ingestion, cleaning, optional entity-aware splitting, validation, and persistence."""
    selected_adapter = adapter or SyntheticTalentAdapter(seed=seed)
    raw_bundle = selected_adapter.load()
    cleaned = clean_and_deduplicate(raw_bundle)

    split_manifest: SplitManifest | None = None
    effective_strategy: SplitStrategy = split_strategy or "job_disjoint"
    if split_strategy is not None:
        cleaned, split_manifest = apply_split_strategy(
            cleaned, split_strategy=split_strategy, seed=seed
        )

    report = validate_dataset_bundle(
        cleaned.candidates,
        cleaned.jobs,
        cleaned.pairs,
        cleaned.career_transitions,
        split_strategy=effective_strategy,
    )
    if not report.valid:
        raise ValueError(f"Dataset validation failed: {report.errors}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cleaned.candidates.to_csv(out / "candidates.csv", index=False)
    cleaned.jobs.to_csv(out / "jobs.csv", index=False)
    cleaned.pairs.to_csv(out / "pairs.csv", index=False)
    cleaned.career_transitions.to_csv(out / "career_transitions.csv", index=False)
    save_dataset_metadata(cleaned.metadata, out / "dataset_metadata.json")
    if split_manifest is not None:
        split_manifest.save(out / "split_manifest.json")
    (out / "quality_report.json").write_text(
        json.dumps({"valid": report.valid, "errors": report.errors, "statistics": report.statistics}, indent=2),
        encoding="utf-8",
    )
    return cleaned, report


def load_processed_bundle(data_dir: Path | str) -> DatasetBundle:
    """Load validated processed tables from disk."""
    from ml.datasets.base import DatasetMetadata

    root = Path(data_dir)
    meta_dict = json.loads((root / "dataset_metadata.json").read_text(encoding="utf-8"))
    metadata = DatasetMetadata(**meta_dict)
    return DatasetBundle(
        candidates=pd.read_csv(root / "candidates.csv"),
        jobs=pd.read_csv(root / "jobs.csv"),
        pairs=pd.read_csv(root / "pairs.csv"),
        career_transitions=pd.read_csv(root / "career_transitions.csv"),
        metadata=metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Talent Intelligence data engineering pipeline.")
    parser.add_argument("--output-dir", type=str, default="data/processed/synthetic_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-candidates", type=int, default=320)
    parser.add_argument("--num-jobs", type=int, default=90)
    args = parser.parse_args()

    adapter = SyntheticTalentAdapter(
        num_candidates=args.num_candidates,
        num_jobs=args.num_jobs,
        seed=args.seed,
    )
    bundle, report = run_data_pipeline(args.output_dir, adapter=adapter, seed=args.seed)
    print(json.dumps({"dataset_version": bundle.metadata.version, "statistics": report.statistics}, indent=2))


if __name__ == "__main__":
    main()
