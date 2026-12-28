"""Train-only feature standardization scaler with deterministic serialization and provenance.

Ensures any data-dependent numeric scaling is fitted strictly on the training split
and serialized with an integrity checksum so validation, test, and online inference
apply the exact training statistics without leakage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScalerProvenance:
    feature_names: list[str]
    fitted_on_split: str
    training_sample_count: int
    training_split_fingerprint: str
    dataset_version: str
    artifact_checksum_sha256: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrainOnlyFeatureScaler:
    """Standardization scaler (`(x - mean) / std`) strictly restricted to training-split fitting."""

    def __init__(self, feature_names: list[str] | None = None, eps: float = 1e-6) -> None:
        self.feature_names = feature_names or []
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.fitted_samples_: int = 0
        self.provenance: ScalerProvenance | None = None

    def fit(
        self,
        x_train: np.ndarray,
        *,
        split_name: str = "train",
        training_split_fingerprint: str = "",
        dataset_version: str = "",
    ) -> TrainOnlyFeatureScaler:
        if split_name != "train":
            raise ValueError(
                f"Preprocessing leakage blocked: scaler may only be fitted on 'train', got '{split_name}'."
            )
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("x_train must be a non-empty 2D numeric array.")

        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        self.std_ = np.where(std < self.eps, 1.0, std)
        self.fitted_samples_ = int(arr.shape[0])
        if not self.feature_names:
            self.feature_names = [f"f_{i}" for i in range(arr.shape[1])]

        payload_hash = self.compute_checksum()
        self.provenance = ScalerProvenance(
            feature_names=list(self.feature_names),
            fitted_on_split="train_only",
            training_sample_count=self.fitted_samples_,
            training_split_fingerprint=training_split_fingerprint,
            dataset_version=dataset_version,
            artifact_checksum_sha256=payload_hash,
            created_at=datetime.now(UTC).isoformat(),
        )
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyFeatureScaler must be fitted on training data before transform().")
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[-1] != self.mean_.shape[0]:
            raise ValueError(f"Expected {self.mean_.shape[0]} features, got {arr.shape[-1]}.")
        out: np.ndarray = np.asarray((arr - self.mean_) / self.std_, dtype=np.float32)
        return out

    def compute_checksum(self) -> str:
        if self.mean_ is None or self.std_ is None:
            return ""
        blob = json.dumps(
            {
                "feature_names": self.feature_names,
                "mean": [round(float(v), 8) for v in self.mean_.tolist()],
                "std": [round(float(v), 8) for v in self.std_.tolist()],
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def save(self, path: Path | str) -> ScalerProvenance:
        if self.mean_ is None or self.std_ is None or self.provenance is None:
            raise RuntimeError("Cannot save unfitted TrainOnlyFeatureScaler.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "feature_names": self.feature_names,
            "eps": self.eps,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "fitted_samples": self.fitted_samples_,
            "provenance": self.provenance.to_dict(),
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return self.provenance

    @classmethod
    def load(cls, path: Path | str, *, expected_checksum: str | None = None) -> TrainOnlyFeatureScaler:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls(feature_names=data["feature_names"], eps=float(data.get("eps", 1e-6)))
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float64)
        scaler.std_ = np.asarray(data["std"], dtype=np.float64)
        scaler.fitted_samples_ = int(data.get("fitted_samples", 0))
        if "provenance" in data and data["provenance"]:
            scaler.provenance = ScalerProvenance(**data["provenance"])
        actual = scaler.compute_checksum()
        if expected_checksum and actual != expected_checksum:
            raise ValueError(f"Scaler checksum mismatch: expected {expected_checksum}, got {actual}")
        return scaler
