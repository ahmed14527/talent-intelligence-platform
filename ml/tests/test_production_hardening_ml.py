"""Regression tests: degree parity, embedding cache keys, promotion evidence, registry locking."""

from __future__ import annotations

import hashlib
import json
import pickle
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.service_auth import create_inference_service_token
from ml.features.education import highest_degree, normalize_degree
from ml.inference import server
from ml.inference.client import RemoteInferenceClient
from ml.inference.engine import CandidatePayload, JobPayload
from ml.inference.errors import InferenceUnavailableError, ModelVersionNotFoundError
from ml.registry.evidence import build_evidence, find_evidence_problems
from ml.registry.store import ModelRegistry
from ml.training.utils import DEGREE_TO_IDX

SECRET = "ml-hardening-service-secret-at-least-32-characters"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Master of Science", "masters"),
        ("M.Sc. Computer Science", "masters"),
        ("MBA", "masters"),
        ("PhD in Physics", "phd"),
        ("Ph.D.", "phd"),
        ("Doctor of Philosophy", "phd"),
        ("Bachelor's degree", "bachelors"),
        ("B.Eng", "bachelors"),
        ("Associate Degree", "associate"),
        ("High School Diploma", "bootcamp"),
        ("ماجستير", "masters"),
        ("بكالوريوس هندسة", "bachelors"),
        ("Certified Scrum Master", "bachelors"),
        ("", "bachelors"),
        (None, "bachelors"),
    ],
)
def test_free_text_degrees_map_to_trained_levels(raw: str | None, expected: str) -> None:
    assert normalize_degree(raw) == expected


def test_canonical_levels_are_unchanged_and_order_does_not_matter() -> None:
    assert [normalize_degree(k) for k in DEGREE_TO_IDX] == list(DEGREE_TO_IDX)
    degrees = ["Bachelor of Science", "PhD", "Master of Arts"]
    assert highest_degree(degrees) == highest_degree(degrees[::-1]) == "phd"


# --- registry --------------------------------------------------------------------------------


def _artifact(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "model.pt").write_bytes(b"weights")
    return path


def _register(reg: ModelRegistry, src: Path, version: str) -> None:
    reg.register_model(
        model_name="matching",
        version=version,
        source_artifact_dir=src,
        checkpoint_filename="model.pt",
        dataset_version="d1",
        data_origin="synthetic",
        git_revision="x",
        seed=1,
        config={},
        metrics={},
    )


def test_concurrent_registrations_do_not_lose_index_entries(tmp_path: Path) -> None:
    src = _artifact(tmp_path / "src")
    root = tmp_path / "reg"
    ModelRegistry(root)
    errors: list[Exception] = []

    def work(i: int) -> None:
        try:
            _register(ModelRegistry(root), src, f"v{i}")  # separate instances, as in processes
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(ModelRegistry(root).list_models("matching")) == 8


def test_promotion_evidence_must_exist_match_and_describe_this_checkpoint(tmp_path: Path) -> None:
    art = _artifact(tmp_path / "a")
    checksum = hashlib.sha256(b"weights").hexdigest()
    good = {"artifact_checksum_sha256": checksum, "dataset_version": "d1"}
    kinds = ("evaluation_report", "fairness_report", "dataset_card")
    for kind in kinds:
        (art / f"{kind}.json").write_text(json.dumps(good))
    files = {k: f"{k}.json" for k in kinds}

    def problems(gov: dict, checkpoint: str = checksum) -> str:
        found = find_evidence_problems(
            art, gov, checkpoint_sha256=checkpoint, dataset_version="d1"
        )
        return "; ".join(found)

    governance = {"evidence": build_evidence(art, files)}
    assert problems(governance) == ""
    assert "missing governance.evidence" in problems({"fairness_reviewed": True})
    assert "different checkpoint" in problems(governance, checkpoint="0" * 64)
    (art / "fairness_report.json").write_text(json.dumps({**good, "edited": True}))
    assert "modified after review" in problems(governance)
    escaped = {"evidence": {k: {"file": "../a/../x.json", "sha256": "0"} for k in kinds}}
    assert "not found inside the artifact" in problems(escaped)


def test_checkpoints_are_loaded_without_executing_pickled_code(tmp_path: Path) -> None:
    class Exploit:
        def __reduce__(self) -> tuple:
            return (print, ("executed",))

    path = tmp_path / "evil.pt"
    torch.save({"model_config": Exploit()}, path)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)
    for source in ("ml/inference/engine.py", "ml/training/evaluate.py", "ml/training/train.py"):
        assert "weights_only=False" not in Path(source).read_text(encoding="utf-8")


# --- engine and server -----------------------------------------------------------------------


@pytest.fixture()
def engine(shared_engine):  # type: ignore[no-untyped-def]
    shared_engine.embedding_cache.clear()
    return shared_engine


def _cand(**kw: object) -> CandidatePayload:
    base: dict = {"candidate_id": "c", "current_role": "ML Engineer", "skills": ["python"]}
    return CandidatePayload(**{**base, **kw})


def _job(**kw: object) -> JobPayload:
    base: dict = {"job_id": "j", "title": "ML Engineer", "required_skills": ["python"]}
    return JobPayload(**{**base, **kw})


def test_cached_embeddings_track_every_model_input(engine) -> None:  # type: ignore[no-untyped-def]
    art = engine._get_or_load("matching", None)
    long_summary = "Built python services. " * 45  # > 1000 characters
    base = engine._encode_candidates([_cand(summary=long_summary)], art)
    for changed in (
        _cand(summary=long_summary, job_history=["Principal Data Scientist"]),
        _cand(summary=long_summary + "Led pytorch research teams."),
    ):
        cached_path = engine._encode_candidates([changed], art)
        engine.embedding_cache.clear()
        np.testing.assert_allclose(cached_path, engine._encode_candidates([changed], art), atol=1e-6)
    assert base.shape[0] == 1

    engine._encode_job(_job(), art)
    with_duties = engine._encode_job(_job(responsibilities="Own ranking models."), art)
    engine.embedding_cache.clear()
    fresh = engine._encode_job(_job(responsibilities="Own ranking models."), art)
    np.testing.assert_allclose(with_duties, fresh, atol=1e-6)


@pytest.fixture()
def remote(engine):  # type: ignore[no-untyped-def]
    server.set_inference_engine_override(engine)
    server.set_service_secret_override(SECRET)
    with TestClient(server.app, raise_server_exceptions=False) as http:
        client = RemoteInferenceClient(
            base_url="http://testserver", service_secret=SECRET, registry_dir=engine.registry.root_dir
        )
        client._client = http  # type: ignore[assignment]
        yield client
    server.set_inference_engine_override(None)
    server.set_service_secret_override(None)


def test_remote_mode_accepts_everything_the_backend_can_send(remote, engine) -> None:  # type: ignore[no-untyped-def]
    cands = [_cand(candidate_id=str(i), education_level="x" * 120) for i in range(100)]
    job = _job(education_requirement="y" * 160)
    ranked = remote.rank_candidates(cands, job)
    assert len(ranked["ranked_candidates"]) == 100
    local = engine.rank_candidates(cands, job)
    assert [r["ranking_score"] for r in ranked["ranked_candidates"]] == [
        r["ranking_score"] for r in local["ranked_candidates"]
    ]


def test_remote_errors_are_typed_and_reference_scores_are_served(remote, engine) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ModelVersionNotFoundError):
        remote.batch_match([_cand()], _job(), model_version="v404")
    scores = remote.reference_scores("matching")
    assert scores and scores == engine.reference_scores("matching")

    unreachable = RemoteInferenceClient(
        base_url="http://127.0.0.1:9", service_secret=SECRET, registry_dir=engine.registry.root_dir
    )
    with pytest.raises(InferenceUnavailableError):
        unreachable.batch_match([_cand()], _job())
    assert unreachable.reference_scores() == []


def test_reference_scores_require_service_authentication(remote) -> None:  # type: ignore[no-untyped-def]
    url = "/v1/models/matching/reference-scores"
    http = remote._client
    assert http.get(url).status_code == 401
    token = create_inference_service_token(secret="another-secret-that-is-also-32-characters-long")
    assert http.get(url, headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert "tip_inference_server_requests_total" in http.get("/metrics").text


@pytest.mark.parametrize("env", ["staging", "production"])
def test_inference_server_refuses_template_secrets(env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", env)
    monkeypatch.delenv("INFERENCE_SERVICE_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="INFERENCE_SERVICE_SECRET"):
        server._get_service_secret()


def test_repository_models_are_still_experimental_and_synthetic() -> None:
    index = Path("models_store/registry_index.json")
    if not index.exists():
        pytest.skip("models_store is not distributed with the repository")
    records = ModelRegistry(index.parent).list_models()
    assert {(r.stage, r.data_origin) for r in records} == {("experimental", "synthetic")}
