"""Local + MLflow-compatible Model Registry preventing silent production overwrites."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class RegistryError(RuntimeError):
    """Raised on registry integrity violations or illegal silent overwrites."""


@dataclass
class RegisteredModelRecord:
    model_name: str
    version: str
    stage: str  # development | staging | production | archived
    artifact_dir: str
    checkpoint_file: str
    artifact_checksum_sha256: str
    dataset_version: str
    data_origin: str
    git_revision: str
    seed: int
    config: dict[str, Any]
    metrics: dict[str, Any]
    mlflow_run_id: str | None
    registered_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelRegistry:
    """File-backed versioned model registry with checksum integrity and stage promotion.

    Guarantees:
    - Never silently overwrites an existing version or production artifact.
    - Verifies SHA-256 checksum before serving any artifact.
    - Stores a full training manifest alongside every registered version.
    """

    def __init__(self, root_dir: Path | str = "./models_store") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "registry_index.json"
        if not self.index_path.exists():
            self._write_index({"models": {}})

    def _read_index(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.index_path.read_text(encoding="utf-8"))
        return data

    def _write_index(self, data: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def register_model(
        self,
        *,
        model_name: str,
        version: str,
        source_artifact_dir: Path,
        checkpoint_filename: str,
        dataset_version: str,
        data_origin: str,
        git_revision: str,
        seed: int,
        config: dict[str, Any],
        metrics: dict[str, Any],
        stage: str = "staging",
        mlflow_run_id: str | None = None,
        allow_overwrite_non_prod: bool = False,
    ) -> RegisteredModelRecord:
        index = self._read_index()
        model_versions: dict[str, Any] = index["models"].setdefault(model_name, {})

        if version in model_versions:
            existing = model_versions[version]
            if existing.get("stage") == "production":
                raise RegistryError(
                    f"Refusing to overwrite production model '{model_name}:{version}'. "
                    "Publish a new immutable version instead."
                )
            if not allow_overwrite_non_prod:
                raise RegistryError(
                    f"Model version '{model_name}:{version}' already exists. "
                    "Use a new version tag."
                )

        dest_dir = self.root_dir / model_name / version
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(source_artifact_dir, dest_dir)

        ckpt_path = dest_dir / checkpoint_filename
        if not ckpt_path.exists():
            raise RegistryError(f"Checkpoint file missing in artifact directory: {ckpt_path}")

        checksum = compute_file_sha256(ckpt_path)
        record = RegisteredModelRecord(
            model_name=model_name,
            version=version,
            stage=stage,
            artifact_dir=str(dest_dir.resolve()),
            checkpoint_file=checkpoint_filename,
            artifact_checksum_sha256=checksum,
            dataset_version=dataset_version,
            data_origin=data_origin,
            git_revision=git_revision,
            seed=seed,
            config=config,
            metrics=metrics,
            mlflow_run_id=mlflow_run_id,
            registered_at=datetime.now(UTC).isoformat(),
        )
        (dest_dir / "manifest.json").write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")

        model_versions[version] = record.to_dict()
        self._write_index(index)
        return record

    def promote_to_production(self, model_name: str, version: str) -> RegisteredModelRecord:
        """Promote a validated staging model to production and archive previous production version."""
        index = self._read_index()
        versions = index["models"].get(model_name, {})
        if version not in versions:
            raise RegistryError(f"Model '{model_name}:{version}' not found in registry.")

        for ver, rec in versions.items():
            if rec.get("stage") == "production" and ver != version:
                rec["stage"] = "archived"
        versions[version]["stage"] = "production"
        self._write_index(index)
        return RegisteredModelRecord(**versions[version])

    def get_version(self, model_name: str, version: str | None = None) -> RegisteredModelRecord | None:
        index = self._read_index()
        versions = index["models"].get(model_name, {})
        if not versions:
            return None
        if version is not None:
            rec = versions.get(version)
            return RegisteredModelRecord(**rec) if rec else None

        # Prefer production, then latest staging/development
        for target_stage in ("production", "staging", "development"):
            candidates = [r for r in versions.values() if r.get("stage") == target_stage]
            if candidates:
                candidates.sort(key=lambda r: r.get("registered_at", ""), reverse=True)
                return RegisteredModelRecord(**candidates[0])
        return None

    def list_models(self, model_name: str | None = None) -> list[RegisteredModelRecord]:
        index = self._read_index()
        out: list[RegisteredModelRecord] = []
        models_dict = index.get("models", {})
        names = [model_name] if model_name else sorted(models_dict.keys())
        for name in names:
            for rec in models_dict.get(name, {}).values():
                out.append(RegisteredModelRecord(**rec))
        out.sort(key=lambda r: (r.model_name, r.registered_at), reverse=True)
        return out

    def verify_artifact_integrity(self, record: RegisteredModelRecord) -> Path:
        """Verify checkpoint file exists and matches its recorded SHA-256 checksum."""
        ckpt = Path(record.artifact_dir) / record.checkpoint_file
        if not ckpt.exists():
            raise RegistryError(f"Artifact file missing on disk: {ckpt}")
        actual = compute_file_sha256(ckpt)
        if actual != record.artifact_checksum_sha256:
            raise RegistryError(
                f"Checksum mismatch for {record.model_name}:{record.version}: "
                f"expected {record.artifact_checksum_sha256}, got {actual}"
            )
        return ckpt
