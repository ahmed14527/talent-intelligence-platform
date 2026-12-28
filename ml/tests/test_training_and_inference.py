"""End-to-end training smoke tests, checkpoint recovery, registry immutability, and inference engine tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.registry.store import ModelRegistry, RegistryError
from ml.training.train import (
    train_career_path_model,
    train_matching_model,
    train_ranking_model,
    train_skill_gap_model,
)


def test_end_to_end_train_checkpoint_recovery_registry_and_inference(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    registry_dir = tmp_path / "models_store"

    base_data_cfg = {
        "processed_dir": str(data_dir),
        "seed": 19,
        "num_candidates": 70,
        "num_jobs": 24,
        "candidates_per_job": 10,
    }

    # 1. Train Model A (Matching) for 2 epochs (synthetic -> experimental, never production)
    match_cfg: dict[str, Any] = {
        "model_type": "matching",
        "version": "v1",
        "stage": "experimental",
        "promote_to_production": False,
        "seed": 19,
        "registry_dir": str(registry_dir),
        "data": base_data_cfg,
        "model": {
            "vocab_size": 512,
            "max_length": 48,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 64,
            "embedding_dim": 32,
            "temperature": 0.08,
        },
        "training": {"device": "cpu", "amp": False, "epochs": 2, "batch_size": 16, "learning_rate": 2e-3},
        "mlflow": {"enabled": False},
    }
    rec_m1 = train_matching_model(match_cfg)
    assert rec_m1.stage == "experimental"
    assert rec_m1.data_origin == "synthetic"
    assert rec_m1.leakage_checks_passed is True
    assert "roc_auc" in rec_m1.metrics["test"]

    # Fail-closed F-03 gate: synthetic model cannot be promoted to production
    with pytest.raises(RegistryError):
        ModelRegistry(registry_dir).promote_to_production("matching", "v1", approver_id="ops-1")

    # Existing immutable version overwrite must be blocked by default
    with pytest.raises(RegistryError):
        train_matching_model(match_cfg)

    # Checkpoint recovery into v2
    ckpt_v1 = Path(rec_m1.artifact_dir) / rec_m1.checkpoint_file
    rec_m2 = train_matching_model(
        {
            **match_cfg,
            "version": "v2",
            "stage": "experimental",
            "promote_to_production": False,
            "training": {**match_cfg["training"], "epochs": 3},
        },
        resume_checkpoint=ckpt_v1,
    )
    assert rec_m2.version == "v2"

    # 2. Train Model B (Ranking)
    rank_cfg = {
        "model_type": "ranking",
        "version": "v1",
        "stage": "experimental",
        "promote_to_production": False,
        "seed": 19,
        "registry_dir": str(registry_dir),
        "data": base_data_cfg,
        "model": {"ranking_mode": "listwise", "hidden_dims": [32, 16]},
        "training": {"device": "cpu", "epochs": 4, "batch_size": 8, "learning_rate": 3e-3},
        "mlflow": {"enabled": False},
    }
    rec_r = train_ranking_model(rank_cfg)
    assert "classical_gbdt_baseline_test" in rec_r.metrics

    # 3. Train Model C (Skill Gap)
    sg_cfg = {
        "model_type": "skill_gap",
        "version": "v1",
        "stage": "experimental",
        "promote_to_production": False,
        "seed": 19,
        "registry_dir": str(registry_dir),
        "data": base_data_cfg,
        "model": {"hidden_dim": 48},
        "training": {"device": "cpu", "epochs": 4, "batch_size": 32, "learning_rate": 3e-3},
        "mlflow": {"enabled": False},
    }
    train_skill_gap_model(sg_cfg)

    # 4. Train Model D (Career Path)
    cp_cfg = {
        "model_type": "career_path",
        "version": "v1",
        "stage": "experimental",
        "promote_to_production": False,
        "seed": 19,
        "registry_dir": str(registry_dir),
        "data": base_data_cfg,
        "model": {"hidden_dim": 48},
        "training": {"device": "cpu", "epochs": 4, "batch_size": 16, "learning_rate": 4e-3},
        "mlflow": {"enabled": False},
    }
    train_career_path_model(cp_cfg)

    # 5. Exercise InferenceEngine across all 4 models + cache + checksum integrity
    engine = InferenceEngine(registry_dir=registry_dir, device="cpu", max_batch_size=4)
    statuses = engine.load_all_available()
    assert all(v.startswith("loaded:") for v in statuses.values())
    assert engine.health()["ready"] is True

    cand_a = CandidatePayload(
        candidate_id="c1",
        current_role="Machine Learning Engineer",
        skills=["python", "pytorch", "deep_learning", "docker", "fastapi"],
        years_experience=5.0,
        education_level="masters",
        summary="Built production PyTorch NLP ranking systems.",
    )
    cand_b = CandidatePayload(
        candidate_id="c2",
        current_role="Frontend Engineer",
        skills=["javascript", "react", "tailwindcss"],
        years_experience=2.0,
        education_level="bachelors",
        summary="Built responsive React web applications.",
    )
    job = JobPayload(
        job_id="j1",
        title="Senior Machine Learning Engineer",
        required_skills=["python", "pytorch", "tensorflow", "docker"],
        preferred_skills=["kubernetes", "mlflow"],
        min_experience_years=4.0,
        education_requirement="bachelors",
        description="Build and serve custom PyTorch models in production.",
    )

    match_res = engine.score_match(cand_a, job)
    assert 0.0 <= match_res["calibrated_confidence"] <= 1.0
    assert "matched_required_skills" in match_res["explanation"]

    # Second call hits embedding cache
    engine.score_match(cand_a, job)
    assert engine.embedding_cache.stats()["hits"] >= 2

    rank_res = engine.rank_candidates([cand_b, cand_a], job)
    assert len(rank_res["ranked_candidates"]) == 2
    assert rank_res["ranked_candidates"][0]["rank_position"] == 1

    gap_res = engine.analyze_skill_gaps(cand_a, job)
    missing_req_names = {s["skill"] for s in gap_res["missing_required_skills"]}
    assert "tensorflow" in missing_req_names
    tf_item = next(s for s in gap_res["missing_required_skills"] if s["skill"] == "tensorflow")
    # PyTorch -> TensorFlow transferable edge must be grounded in taxonomy
    assert any(src["candidate_skill"] == "pytorch" for src in tf_item["transferable_sources"])

    cp_res = engine.recommend_career_paths(cand_a, top_k=3)
    assert len(cp_res["recommendations"]) == 3
    assert all(r["is_hiring_probability"] is False for r in cp_res["recommendations"])

    # Tampering with checkpoint must fail SHA-256 verification
    ckpt_v1.write_bytes(b"corrupted")
    with pytest.raises(RegistryError):
        ModelRegistry(registry_dir).verify_artifact_integrity(rec_m1)

    engine.shutdown()
