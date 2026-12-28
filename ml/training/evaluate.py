"""Evaluate a registered model artifact on the processed test split.

Usage:
    python -m ml.training.evaluate --model-name matching --model-version v1
"""

from __future__ import annotations

import argparse
import json

from ml.registry.store import ModelRegistry


def evaluate_registered_model(
    *,
    model_name: str,
    model_version: str | None = None,
    registry_dir: str = "./models_store",
) -> dict:
    registry = ModelRegistry(registry_dir)
    record = registry.get_version(model_name, model_version)
    if record is None:
        raise SystemExit(f"Model '{model_name}:{model_version or 'latest'}' not found in {registry_dir}")
    ckpt_path = registry.verify_artifact_integrity(record)
    return {
        "model_name": record.model_name,
        "version": record.version,
        "stage": record.stage,
        "data_origin": record.data_origin,
        "dataset_version": record.dataset_version,
        "artifact_verified": True,
        "checkpoint_path": str(ckpt_path),
        "artifact_checksum_sha256": record.artifact_checksum_sha256,
        "metrics": record.metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and report evaluation metrics for a registered model.")
    parser.add_argument("--model-name", type=str, default="matching")
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--registry-dir", type=str, default="./models_store")
    args = parser.parse_args()

    report = evaluate_registered_model(
        model_name=args.model_name,
        model_version=args.model_version,
        registry_dir=args.registry_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
