"""Local + MLflow-compatible Model Registry with fail-closed production governance.

Enforces:
- Explicit lifecycle: experimental -> validated -> staging -> production -> archived.
- Fail-closed production promotion gate: synthetic-only models, missing provenance,
  unverified leakage checks, tampered checksums, or manifest/index disagreements can
  NEVER enter `production` through any API, CLI, training, or export path.
- Synchronized writes to both `registry_index.json` and `<artifact_dir>/manifest.json`.
- Immutable historical versions (never silently overwrites existing or production versions).
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ml.datasets.base import TRUSTED_REAL_DATA_ORIGINS
from ml.registry.evidence import find_evidence_problems
from ml.registry.locking import exclusive_file_lock

VALID_STAGES: tuple[str, ...] = (
    "experimental",
    "validated",
    "staging",
    "production",
    "archived",
)
LEGACY_READ_STAGES: tuple[str, ...] = ("development",)
ALL_ALLOWED_READ_STAGES: frozenset[str] = frozenset(VALID_STAGES + LEGACY_READ_STAGES)


class RegistryError(RuntimeError):
    """Raised on registry integrity, governance, or illegal overwrite violations."""


@dataclass
class RegisteredModelRecord:
    model_name: str
    version: str
    stage: str  # experimental | validated | staging | production | archived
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
    training_run_id: str | None = None
    split_strategy: str | None = None
    split_manifest_sha256: str | None = None
    tokenizer_checksum_sha256: str | None = None
    leakage_checks_passed: bool = False
    governance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegisteredModelRecord:
        allowed_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in allowed_keys}
        return cls(**filtered)


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _serialized[**P, T](method: Callable[P, T]) -> Callable[P, T]:
    """Run a registry mutation while holding the exclusive index lock."""

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        registry = cast("ModelRegistry", args[0])
        with registry._mutating():
            return method(*args, **kwargs)

    return wrapper


class ModelRegistry:
    """File-backed versioned model registry with checksum integrity and fail-closed governance."""

    def __init__(self, root_dir: Path | str = "./models_store") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "registry_index.json"
        self._mutex = threading.RLock()
        self._lock_depth = 0
        if not self.index_path.exists():
            self._write_index({"models": {}})

    @contextmanager
    def _mutating(self) -> Iterator[None]:
        """Serialize index updates across threads and processes (re-entrant per thread).

        Two concurrent registrations would otherwise both read the old index and the second
        write would silently drop the first one's version or promotion.
        """
        with self._mutex:
            if self._lock_depth > 0:
                yield
                return
            with exclusive_file_lock(self.root_dir / ".registry.lock"):
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1

    def _read_index(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.index_path.read_text(encoding="utf-8"))
        return data

    def _write_index(self, data: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def resolve_artifact_dir(self, record: RegisteredModelRecord) -> Path:
        """Resolve a model's artifact directory portably across host OS and container mounts."""
        canonical = (self.root_dir / record.model_name / record.version).resolve()
        if canonical.exists():
            return canonical
        return Path(record.artifact_dir)

    def _hydrate_record(self, raw: dict[str, Any]) -> RegisteredModelRecord:
        rec = RegisteredModelRecord.from_dict(raw)
        rec.artifact_dir = str(self.resolve_artifact_dir(rec))
        return rec

    def _write_manifest(self, record: RegisteredModelRecord) -> None:
        manifest_path = self.resolve_artifact_dir(record) / "manifest.json"
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(manifest_path)

    def _read_manifest(self, record: RegisteredModelRecord) -> dict[str, Any]:
        manifest_path = self.resolve_artifact_dir(record) / "manifest.json"
        if not manifest_path.exists():
            raise RegistryError(
                f"Manifest missing for '{record.model_name}:{record.version}': {manifest_path}"
            )
        data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data

    def verify_manifest_consistency(self, record: RegisteredModelRecord) -> dict[str, Any]:
        """Verify on-disk manifest.json agrees with registry_index.json metadata."""
        manifest = self._read_manifest(record)
        critical_fields = (
            "model_name",
            "version",
            "stage",
            "artifact_checksum_sha256",
            "dataset_version",
            "data_origin",
        )
        mismatches: list[str] = []
        rec_dict = record.to_dict()
        for fld in critical_fields:
            if manifest.get(fld) != rec_dict.get(fld):
                mismatches.append(f"{fld}(index={rec_dict.get(fld)!r}, manifest={manifest.get(fld)!r})")
        if mismatches:
            raise RegistryError(
                f"Registry/manifest inconsistency for '{record.model_name}:{record.version}': "
                + "; ".join(mismatches)
            )
        return manifest

    def validate_production_eligibility(
        self,
        record: RegisteredModelRecord,
        *,
        approver_id: str | None = None,
        check_manifest_sync: bool = True,
    ) -> None:
        """Fail-closed production promotion policy (F-03).

        Blocks promotion if data_origin is synthetic/missing/unverified, leakage checks failed,
        checksums or manifest disagree, or governance review flags are incomplete.
        """
        reasons: list[str] = []

        origin = str(record.data_origin or "").strip().lower()
        if not origin:
            reasons.append("missing data_origin provenance")
        elif origin == "synthetic":
            reasons.append(
                "synthetic-only models cannot be promoted to 'production' (use 'experimental' or 'staging')"
            )
        elif origin not in TRUSTED_REAL_DATA_ORIGINS:
            reasons.append(f"untrusted or unknown data_origin '{record.data_origin}'")

        gov = record.governance or {}
        if gov.get("real_data_verified") is not True:
            reasons.append("trusted evaluation pipeline flag governance.real_data_verified != true")
        if not record.leakage_checks_passed or gov.get("leakage_verified") is not True:
            reasons.append("automated data leakage checks not verified (leakage_checks_passed != true)")
        if not record.split_strategy or not record.split_manifest_sha256:
            reasons.append("missing split_strategy or split_manifest_sha256 provenance")
        if not record.dataset_version:
            reasons.append("missing dataset_version provenance")
        if not isinstance(record.metrics, dict) or not record.metrics.get("test"):
            reasons.append("missing held-out test evaluation metrics")
        if gov.get("evaluation_verified") is not True:
            reasons.append("governance.evaluation_verified != true")
        if gov.get("feature_contract_compatible") is not True:
            reasons.append("governance.feature_contract_compatible != true")
        if gov.get("fairness_reviewed") is not True:
            reasons.append("governance.fairness_reviewed != true")
        if gov.get("documentation_complete") is not True:
            reasons.append("governance.documentation_complete != true")
        reasons.extend(
            find_evidence_problems(
                self.resolve_artifact_dir(record)
                if check_manifest_sync
                else Path(record.artifact_dir),
                gov,
                checkpoint_sha256=record.artifact_checksum_sha256,
                dataset_version=record.dataset_version,
            )
        )
        if not (approver_id or gov.get("approver_id")):
            reasons.append("explicit platform-level approver_id is required for production promotion")

        if check_manifest_sync:
            try:
                self.verify_manifest_consistency(record)
            except RegistryError as exc:
                reasons.append(str(exc))

        try:
            self.verify_artifact_integrity(record, check_manifest=False)
        except RegistryError as exc:
            reasons.append(str(exc))

        if reasons:
            raise RegistryError(
                f"Production promotion blocked for '{record.model_name}:{record.version}': "
                + "; ".join(reasons)
            )

    @_serialized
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
        stage: str = "experimental",
        mlflow_run_id: str | None = None,
        allow_overwrite_non_prod: bool = False,
        training_run_id: str | None = None,
        split_strategy: str | None = None,
        split_manifest_sha256: str | None = None,
        tokenizer_checksum_sha256: str | None = None,
        leakage_checks_passed: bool = False,
        governance: dict[str, Any] | None = None,
        approver_id: str | None = None,
    ) -> RegisteredModelRecord:
        if stage not in VALID_STAGES:
            raise RegistryError(f"Invalid lifecycle stage '{stage}'. Allowed: {VALID_STAGES}")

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

        src_ckpt = source_artifact_dir / checkpoint_filename
        if not src_ckpt.exists():
            raise RegistryError(f"Checkpoint file missing in source artifact directory: {src_ckpt}")

        src_tok = source_artifact_dir / "tokenizer.json"
        computed_tok_sha = tokenizer_checksum_sha256
        if src_tok.exists() and not computed_tok_sha:
            computed_tok_sha = compute_file_sha256(src_tok)

        checksum = compute_file_sha256(src_ckpt)
        dest_dir = self.root_dir / model_name / version
        now_iso = datetime.now(UTC).isoformat()
        gov_payload = dict(governance or {})
        gov_payload.setdefault(
            "lifecycle_history",
            [
                {
                    "timestamp": now_iso,
                    "from_stage": None,
                    "to_stage": stage,
                    "actor": approver_id or "training_pipeline",
                    "reason": "initial_registration",
                }
            ],
        )

        # Pre-validate BEFORE copying files if caller attempts direct registration into production
        candidate_record = RegisteredModelRecord(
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
            registered_at=now_iso,
            training_run_id=training_run_id,
            split_strategy=split_strategy,
            split_manifest_sha256=split_manifest_sha256,
            tokenizer_checksum_sha256=computed_tok_sha,
            leakage_checks_passed=leakage_checks_passed,
            governance=gov_payload,
        )
        if stage == "production":
            # Temporarily verify against source dir to avoid leaving partial dest artifacts on block
            probe = RegisteredModelRecord.from_dict(
                {**candidate_record.to_dict(), "artifact_dir": str(source_artifact_dir.resolve())}
            )
            self.validate_production_eligibility(probe, approver_id=approver_id, check_manifest_sync=False)

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(source_artifact_dir, dest_dir)

        self._write_manifest(candidate_record)
        model_versions[version] = candidate_record.to_dict()
        self._write_index(index)
        return candidate_record

    @_serialized
    def transition_stage(
        self,
        model_name: str,
        version: str,
        *,
        target_stage: str,
        actor: str,
        reason: str,
    ) -> RegisteredModelRecord:
        """Transition a registered model to a valid lifecycle stage, syncing manifest & index."""
        if target_stage not in VALID_STAGES:
            raise RegistryError(f"Invalid target stage '{target_stage}'. Allowed: {VALID_STAGES}")
        if target_stage == "production":
            return self.promote_to_production(model_name, version, approver_id=actor, reason=reason)

        index = self._read_index()
        versions = index["models"].get(model_name, {})
        if version not in versions:
            raise RegistryError(f"Model '{model_name}:{version}' not found in registry.")

        record = RegisteredModelRecord.from_dict(versions[version])
        self.verify_artifact_integrity(record, check_manifest=False)

        prev_stage = record.stage
        record.stage = target_stage
        history = list((record.governance or {}).get("lifecycle_history", []))
        history.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "from_stage": prev_stage,
                "to_stage": target_stage,
                "actor": actor,
                "reason": reason,
            }
        )
        record.governance = {**(record.governance or {}), "lifecycle_history": history}

        self._write_manifest(record)
        versions[version] = record.to_dict()
        self._write_index(index)
        return record

    @_serialized
    def promote_to_production(
        self,
        model_name: str,
        version: str,
        *,
        approver_id: str | None = None,
        reason: str = "authorized_production_promotion",
    ) -> RegisteredModelRecord:
        """Promote a fully validated non-synthetic model to production (fail closed).

        Synchronizes BOTH `registry_index.json` and `manifest.json` for the promoted
        version AND any archived prior production version.
        """
        index = self._read_index()
        versions = index["models"].get(model_name, {})
        if version not in versions:
            raise RegistryError(f"Model '{model_name}:{version}' not found in registry.")

        record = RegisteredModelRecord.from_dict(versions[version])
        self.validate_production_eligibility(record, approver_id=approver_id, check_manifest_sync=True)

        now_iso = datetime.now(UTC).isoformat()
        effective_approver = approver_id or str((record.governance or {}).get("approver_id", ""))

        # Archive any prior production version and sync its manifest.json too
        for ver, raw_rec in versions.items():
            if raw_rec.get("stage") == "production" and ver != version:
                prior = RegisteredModelRecord.from_dict(raw_rec)
                prior_hist = list((prior.governance or {}).get("lifecycle_history", []))
                prior_hist.append(
                    {
                        "timestamp": now_iso,
                        "from_stage": "production",
                        "to_stage": "archived",
                        "actor": effective_approver,
                        "reason": f"superseded_by:{version}",
                    }
                )
                prior.stage = "archived"
                prior.governance = {**(prior.governance or {}), "lifecycle_history": prior_hist}
                self._write_manifest(prior)
                versions[ver] = prior.to_dict()

        prev_stage = record.stage
        hist = list((record.governance or {}).get("lifecycle_history", []))
        hist.append(
            {
                "timestamp": now_iso,
                "from_stage": prev_stage,
                "to_stage": "production",
                "actor": effective_approver,
                "reason": reason,
            }
        )
        record.stage = "production"
        record.governance = {
            **(record.governance or {}),
            "approver_id": effective_approver,
            "promoted_at": now_iso,
            "lifecycle_history": hist,
        }
        self._write_manifest(record)
        versions[version] = record.to_dict()
        self._write_index(index)
        return record

    @_serialized
    def reconcile_governance(
        self,
        *,
        actor: str = "f03_governance_reconciliation",
        reason: str = "Demote synthetic-only or unverified models from production and sync manifests",
    ) -> dict[str, Any]:
        """Audit all registered models, demote synthetic/ineligible production entries to experimental,
        synchronize all manifest.json files without altering checkpoints or historical metrics,
        and write an auditable governance reconciliation report.
        """
        index = self._read_index()
        actions: list[dict[str, Any]] = []
        now_iso = datetime.now(UTC).isoformat()

        for model_name, versions in sorted(index.get("models", {}).items()):
            for ver, raw_rec in sorted(versions.items()):
                rec = RegisteredModelRecord.from_dict(raw_rec)
                ckpt_ok = True
                try:
                    self.verify_artifact_integrity(rec, check_manifest=False)
                except RegistryError:
                    ckpt_ok = False

                manifest_stage_before: str | None = None
                manifest_path = self.resolve_artifact_dir(rec) / "manifest.json"
                if manifest_path.exists():
                    manifest_stage_before = json.loads(manifest_path.read_text(encoding="utf-8")).get("stage")

                index_stage_before = rec.stage
                demoted = False
                if rec.stage == "production":
                    try:
                        self.validate_production_eligibility(
                            rec,
                            approver_id=(rec.governance or {}).get("approver_id") or "audit_check",
                            check_manifest_sync=False,
                        )
                    except RegistryError as exc:
                        rec.stage = "experimental"
                        demoted = True
                        hist = list((rec.governance or {}).get("lifecycle_history", []))
                        hist.append(
                            {
                                "timestamp": now_iso,
                                "from_stage": index_stage_before,
                                "to_stage": "experimental",
                                "actor": actor,
                                "reason": f"{reason} ({exc})",
                            }
                        )
                        rec.governance = {
                            **(rec.governance or {}),
                            "real_data_verified": False,
                            "production_eligible": False,
                            "reconciled_at": now_iso,
                            "lifecycle_history": hist,
                        }

                if demoted or manifest_stage_before != rec.stage:
                    self._write_manifest(rec)
                    versions[ver] = rec.to_dict()
                    actions.append(
                        {
                            "model_name": model_name,
                            "version": ver,
                            "data_origin": rec.data_origin,
                            "index_stage_before": index_stage_before,
                            "manifest_stage_before": manifest_stage_before,
                            "stage_after": rec.stage,
                            "demoted_from_production": demoted,
                            "checkpoint_sha256": rec.artifact_checksum_sha256,
                            "checkpoint_integrity_ok": ckpt_ok,
                        }
                    )

        self._write_index(index)
        report = {
            "reconciled_at": now_iso,
            "actor": actor,
            "reason": reason,
            "actions_count": len(actions),
            "actions": actions,
        }
        (self.root_dir / "governance_reconciliation.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report

    def get_version(self, model_name: str, version: str | None = None) -> RegisteredModelRecord | None:
        index = self._read_index()
        versions = index["models"].get(model_name, {})
        if not versions:
            return None
        if version is not None:
            rec = versions.get(version)
            return self._hydrate_record(rec) if rec else None

        # Prefer production, then staging, validated, experimental, legacy development
        for target_stage in ("production", "staging", "validated", "experimental", "development"):
            candidates = [r for r in versions.values() if r.get("stage") == target_stage]
            if candidates:
                candidates.sort(key=lambda r: r.get("registered_at", ""), reverse=True)
                return self._hydrate_record(candidates[0])
        return None

    def list_models(self, model_name: str | None = None) -> list[RegisteredModelRecord]:
        index = self._read_index()
        out: list[RegisteredModelRecord] = []
        models_dict = index.get("models", {})
        names = [model_name] if model_name else sorted(models_dict.keys())
        for name in names:
            for rec in models_dict.get(name, {}).values():
                out.append(self._hydrate_record(rec))
        out.sort(key=lambda r: (r.model_name, r.registered_at), reverse=True)
        return out

    def verify_artifact_integrity(
        self,
        record: RegisteredModelRecord,
        *,
        check_manifest: bool = True,
    ) -> Path:
        """Verify checkpoint SHA-256, tokenizer SHA-256 (if present), and manifest agreement."""
        if check_manifest:
            self.verify_manifest_consistency(record)

        art_dir = self.resolve_artifact_dir(record)
        ckpt = art_dir / record.checkpoint_file
        if not ckpt.exists():
            raise RegistryError(f"Artifact file missing on disk: {ckpt}")
        actual = compute_file_sha256(ckpt)
        if actual != record.artifact_checksum_sha256:
            raise RegistryError(
                f"Checksum mismatch for {record.model_name}:{record.version}: "
                f"expected {record.artifact_checksum_sha256}, got {actual}"
            )

        tok_path = art_dir / "tokenizer.json"
        if record.tokenizer_checksum_sha256:
            if not tok_path.exists():
                raise RegistryError(f"Tokenizer file missing on disk: {tok_path}")
            actual_tok = compute_file_sha256(tok_path)
            if actual_tok != record.tokenizer_checksum_sha256:
                raise RegistryError(
                    f"Tokenizer checksum mismatch for {record.model_name}:{record.version}: "
                    f"expected {record.tokenizer_checksum_sha256}, got {actual_tok}"
                )
        return ckpt
