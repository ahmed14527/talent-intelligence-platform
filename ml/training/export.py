"""Export a registered model version as a self-contained deployment bundle with manifest & checksum.

Usage:
    python -m ml.training.export --model-name matching --model-version v1 --output-dir artifacts/exports
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ml.registry.store import ModelRegistry


def export_model_bundle(
    *,
    model_name: str,
    model_version: str | None = None,
    registry_dir: str = "./models_store",
    output_dir: str = "./artifacts/exports",
    promote: bool = False,
    approver_id: str | None = None,
) -> Path:
    registry = ModelRegistry(registry_dir)
    record = registry.get_version(model_name, model_version)
    if record is None:
        raise SystemExit(f"Model '{model_name}:{model_version or 'latest'}' not found.")
    registry.verify_artifact_integrity(record)

    if promote:
        record = registry.promote_to_production(
            record.model_name,
            record.version,
            approver_id=approver_id,
            reason="cli_export_promotion",
        )

    dest = Path(output_dir) / f"{record.model_name}_{record.version}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(Path(record.artifact_dir), dest)
    (dest / "export_manifest.json").write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a verified model artifact bundle.")
    parser.add_argument("--model-name", type=str, default="matching")
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--registry-dir", type=str, default="./models_store")
    parser.add_argument("--output-dir", type=str, default="./artifacts/exports")
    parser.add_argument("--promote", action="store_true", help="Promote version to production stage")
    parser.add_argument(
        "--approver-id", type=str, default=None, help="Accountable approver; required with --promote"
    )
    args = parser.parse_args()
    if args.promote and not args.approver_id:
        parser.error("--promote requires --approver-id")

    dest = export_model_bundle(
        model_name=args.model_name,
        model_version=args.model_version,
        registry_dir=args.registry_dir,
        output_dir=args.output_dir,
        promote=args.promote,
        approver_id=args.approver_id,
    )
    print(json.dumps({"exported_to": str(dest.resolve())}, indent=2))


if __name__ == "__main__":
    main()
