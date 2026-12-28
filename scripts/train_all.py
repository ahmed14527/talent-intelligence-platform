"""Train, evaluate, and register all 4 PyTorch models reproducibly with MLflow tracking."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ml.datasets.pipeline import run_data_pipeline
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.training.train import train_from_config

CONFIGS = [
    "configs/matching.yaml",
    "configs/ranking.yaml",
    "configs/skill_gap.yaml",
    "configs/career_path.yaml",
]


def main() -> None:
    t_start = time.perf_counter()
    data_dir = Path("data/processed/synthetic_v2_candidate_disjoint")
    bundle, report = run_data_pipeline(
        data_dir,
        adapter=SyntheticTalentAdapter(num_candidates=320, num_jobs=90, candidates_per_job=16, seed=42),
        seed=42,
        split_strategy="candidate_disjoint",
    )
    summary: dict = {
        "dataset": {
            "version": bundle.metadata.version,
            "data_origin": bundle.metadata.data_origin,
            "checksum_sha256": bundle.metadata.checksum_sha256,
            "statistics": report.statistics,
        },
        "models": {},
    }

    for cfg_path in CONFIGS:
        t0 = time.perf_counter()
        record = train_from_config(cfg_path)
        elapsed = round(time.perf_counter() - t0, 2)
        summary["models"][record.model_name] = {
            "version": record.version,
            "stage": record.stage,
            "training_seconds": elapsed,
            "mlflow_run_id": record.mlflow_run_id,
            "artifact_checksum_sha256": record.artifact_checksum_sha256,
            "metrics": record.metrics,
        }

    summary["total_seconds"] = round(time.perf_counter() - t_start, 2)
    out_path = Path("artifacts/training_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
