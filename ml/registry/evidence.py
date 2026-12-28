"""Verifiable review evidence required before a model may enter `production`.

Boolean governance flags are self-asserted. Promotion additionally requires the reviewed
documents themselves, stored with the artifact, hashed in the governance record, and naming the
exact checkpoint they describe, so approval of one model cannot be reused for another.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_EVIDENCE: tuple[str, ...] = ("evaluation_report", "fairness_report", "dataset_card")


def build_evidence(artifact_dir: Path, files: dict[str, str]) -> dict[str, dict[str, str]]:
    """Describe evidence files (paths relative to `artifact_dir`) for `governance["evidence"]`."""
    return {
        kind: {
            "file": relative,
            "sha256": hashlib.sha256((artifact_dir / relative).read_bytes()).hexdigest(),
        }
        for kind, relative in files.items()
    }


def find_evidence_problems(
    artifact_dir: Path,
    governance: dict[str, Any],
    *,
    checkpoint_sha256: str,
    dataset_version: str,
) -> list[str]:
    """Return every reason the recorded evidence is missing, altered, or about another model."""
    evidence = governance.get("evidence")
    if not isinstance(evidence, dict):
        return ["missing governance.evidence (evaluation, fairness, and dataset documents)"]

    problems: list[str] = []
    root = artifact_dir.resolve()
    for kind in REQUIRED_EVIDENCE:
        entry = evidence.get(kind)
        if not isinstance(entry, dict) or not entry.get("file") or not entry.get("sha256"):
            problems.append(f"missing evidence '{kind}'")
            continue
        path = (root / str(entry["file"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            problems.append(f"evidence '{kind}' file not found inside the artifact")
            continue
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            problems.append(f"evidence '{kind}' was modified after review (checksum mismatch)")
            continue
        try:
            document = json.loads(content)
        except ValueError:
            problems.append(f"evidence '{kind}' is not valid JSON")
            continue
        if not isinstance(document, dict):
            problems.append(f"evidence '{kind}' is not a JSON object")
        elif kind == "dataset_card":
            if document.get("dataset_version") != dataset_version:
                problems.append("evidence 'dataset_card' describes a different dataset_version")
        elif document.get("artifact_checksum_sha256") != checkpoint_sha256:
            problems.append(f"evidence '{kind}' describes a different checkpoint")
    return problems
