"""F-03 Remediation Runner: Reconcile v1 governance, retrain immutable v2 models,
re-evaluate from saved checkpoints, and benchmark job-disjoint & strict cold-start tracks.

Preserves all historical v1 checkpoints/metrics untouched while demoting synthetic-only
v1 models from `production` -> `experimental` and synchronizing `manifest.json` files.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from ml.datasets.pipeline import run_data_pipeline
from ml.datasets.splits import SplitStrategy
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.registry.store import ModelRegistry
from ml.training.evaluate import evaluate_registered_model
from ml.training.train import (
    train_career_path_model,
    train_from_config,
    train_matching_model,
    train_ranking_model,
    train_skill_gap_model,
)

CONFIG_PATHS = {
    "matching": "configs/matching.yaml",
    "ranking": "configs/ranking.yaml",
    "skill_gap": "configs/skill_gap.yaml",
    "career_path": "configs/career_path.yaml",
}


def _train_track_in_isolation(
    *,
    split_strategy: SplitStrategy,
    ratios: list[float],
) -> dict[str, Any]:
    """Train & evaluate all 4 models on a dedicated split track in an isolated temp registry."""
    track_out: dict[str, Any] = {"split_strategy": split_strategy, "models": {}}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        data_dir = tmp / f"data_{split_strategy}"
        reg_dir = tmp / f"registry_{split_strategy}"

        bundle, report = run_data_pipeline(
            data_dir,
            adapter=SyntheticTalentAdapter(
                num_candidates=320, num_jobs=90, candidates_per_job=16, seed=42
            ),
            seed=42,
            split_strategy=split_strategy,
        )
        split_manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
        track_out["split_summary"] = {
            "dataset_version": bundle.metadata.version,
            "candidate_counts": split_manifest["candidate_counts"],
            "job_counts": split_manifest["job_counts"],
            "pair_counts": split_manifest["pair_counts"],
            "transition_counts": split_manifest["transition_counts"],
            "discarded_cross_block_pairs": split_manifest["discarded_cross_block_pairs"],
            "overlap_report": split_manifest["overlap_report"],
            "ranking_query_audit": split_manifest["ranking_query_audit"],
            "split_fingerprint_sha256": split_manifest["split_fingerprint_sha256"],
        }

        trainers = {
            "matching": train_matching_model,
            "ranking": train_ranking_model,
            "skill_gap": train_skill_gap_model,
            "career_path": train_career_path_model,
        }
        for model_name, cfg_path in CONFIG_PATHS.items():
            cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
            cfg["registry_dir"] = str(reg_dir)
            cfg["version"] = f"eval_{split_strategy}"
            cfg["stage"] = "experimental"
            cfg["promote_to_production"] = False
            cfg["mlflow"] = {"enabled": False}
            cfg["data"]["processed_dir"] = str(data_dir)
            cfg["data"]["split_strategy"] = split_strategy
            cfg["data"]["split_ratios"] = ratios

            t0 = time.perf_counter()
            rec = trainers[model_name](cfg)
            elapsed = round(time.perf_counter() - t0, 2)
            track_out["models"][model_name] = {
                "training_seconds": elapsed,
                "checkpoint_sha256": rec.artifact_checksum_sha256,
                "tokenizer_sha256": rec.tokenizer_checksum_sha256,
                "metrics": rec.metrics,
            }
    return track_out


def main() -> None:
    t_all = time.perf_counter()
    registry = ModelRegistry("./models_store")

    # 1. Reconcile existing v1 registry state (demote synthetic v1 from production -> experimental, sync manifests)
    reconciliation = registry.reconcile_governance(
        actor="f03_remediation_script",
        reason="F-03 governance remediation: demote synthetic-only v1 models from production to experimental and sync manifests",
    )

    # 2. Generate clean candidate_disjoint processed dataset for v2
    data_v2_dir = Path("data/processed/synthetic_v2_candidate_disjoint")
    bundle_v2, report_v2 = run_data_pipeline(
        data_v2_dir,
        adapter=SyntheticTalentAdapter(
            num_candidates=320, num_jobs=90, candidates_per_job=16, seed=42
        ),
        seed=42,
        split_strategy="candidate_disjoint",
    )
    v2_split_manifest = json.loads((data_v2_dir / "split_manifest.json").read_text(encoding="utf-8"))

    # 3. Retrain all 4 models into fresh immutable v2 versions in models_store/
    v2_results: dict[str, Any] = {}
    recomputed_checks: dict[str, Any] = {}
    for model_name, cfg_path in CONFIG_PATHS.items():
        existing_v2 = registry.get_version(model_name, "v2")
        if existing_v2 is not None:
            rec = existing_v2
            elapsed = 0.0
        else:
            t0 = time.perf_counter()
            rec = train_from_config(cfg_path)
            elapsed = round(time.perf_counter() - t0, 2)

        v2_results[model_name] = {
            "version": rec.version,
            "stage": rec.stage,
            "data_origin": rec.data_origin,
            "dataset_version": rec.dataset_version,
            "split_strategy": rec.split_strategy,
            "split_manifest_sha256": rec.split_manifest_sha256,
            "training_run_id": rec.training_run_id,
            "mlflow_run_id": rec.mlflow_run_id,
            "checkpoint_sha256": rec.artifact_checksum_sha256,
            "tokenizer_sha256": rec.tokenizer_checksum_sha256,
            "training_seconds": elapsed,
            "metrics": rec.metrics,
        }
        # Independently recompute from immutable disk checkpoint
        recomputed_checks[model_name] = evaluate_registered_model(
            model_name=model_name,
            model_version="v2",
            registry_dir="./models_store",
            recompute=True,
        )

    # 4. Run isolated job_disjoint and strict_cold_start tracks (no candidate+job leakage)
    job_disjoint_track = _train_track_in_isolation(
        split_strategy="job_disjoint", ratios=[0.70, 0.15, 0.15]
    )
    strict_cold_start_track = _train_track_in_isolation(
        split_strategy="strict_cold_start", ratios=[0.65, 0.175, 0.175]
    )

    # 5. Collect preserved historical v1 records for comparison
    v1_results: dict[str, Any] = {}
    for model_name in CONFIG_PATHS:
        r1 = registry.get_version(model_name, "v1")
        if r1 is not None:
            v1_results[model_name] = {
                "version": r1.version,
                "stage": r1.stage,
                "checkpoint_sha256": r1.artifact_checksum_sha256,
                "metrics": r1.metrics,
            }

    summary = {
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "reconciliation": reconciliation,
        "v2_dataset": {
            "version": bundle_v2.metadata.version,
            "data_origin": bundle_v2.metadata.data_origin,
            "checksum_sha256": bundle_v2.metadata.checksum_sha256,
            "quality_statistics": report_v2.statistics,
            "split_summary": {
                "candidate_counts": v2_split_manifest["candidate_counts"],
                "job_counts": v2_split_manifest["job_counts"],
                "pair_counts": v2_split_manifest["pair_counts"],
                "transition_counts": v2_split_manifest["transition_counts"],
                "overlap_report": v2_split_manifest["overlap_report"],
                "duplicate_counts": v2_split_manifest["duplicate_counts"],
                "ranking_query_audit": v2_split_manifest["ranking_query_audit"],
                "split_fingerprint_sha256": v2_split_manifest["split_fingerprint_sha256"],
                "temporal_validation_status": v2_split_manifest["temporal_validation_status"],
            },
        },
        "historical_v1": v1_results,
        "v2_candidate_disjoint": v2_results,
        "v2_independent_recomputation": {
            k: {
                "artifact_verified": v["artifact_verified"],
                "split_id": v["split_id"],
                "recomputed_metrics": v["recomputed_metrics"],
            }
            for k, v in recomputed_checks.items()
        },
        "job_disjoint_track": job_disjoint_track,
        "strict_cold_start_track": strict_cold_start_track,
    }
    out = Path("artifacts/f03_evaluation_comparison.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"F-03 retraining & multi-track evaluation complete in {summary['total_seconds']}s -> {out}")


if __name__ == "__main__":
    main()
