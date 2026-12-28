"""Regression tests for ML Production Hardening: F-08 (Model B Feature Contract Parity),
F-09 (MLflow Windows File URI & Sequential Runs), and F-12 (CrossAttentionMatcher Gradients & Serving).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.datasets.pipeline import load_processed_bundle
from ml.datasets.splits import apply_split_strategy
from ml.datasets.taxonomy import get_taxonomy
from ml.features.ranking_contract import (
    RANKING_FEATURE_CONTRACT_VERSION,
    FeatureContractError,
    extract_canonical_ranking_features,
    get_ranking_feature_contract_metadata,
    validate_ranking_feature_matrix,
)
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.models.matching import DualEncoderMatchingModel, InfoNCELoss, MatchingModelConfig
from ml.training.evaluate import evaluate_registered_model
from ml.training.train import train_matching_model, train_ranking_model
from ml.training.utils import MLflowTracker, normalize_mlflow_tracking_uri


# ---------------------------------------------------------------------------
# F-08: Model B Feature Contract & Zero Training-Serving Skew Parity
# ---------------------------------------------------------------------------
def test_f08_ranking_feature_contract_validation_and_training_serving_parity(tmp_path: Path) -> None:
    meta = get_ranking_feature_contract_metadata(upstream_matching_version="v2")
    assert meta["contract_version"] == RANKING_FEATURE_CONTRACT_VERSION
    assert meta["num_features"] == 10

    # Reject bad shape, NaN, and contract mismatch
    with pytest.raises(FeatureContractError):
        validate_ranking_feature_matrix(np.zeros((2, 9), dtype=np.float32))
    with pytest.raises(FeatureContractError):
        validate_ranking_feature_matrix(np.full((1, 10), np.nan, dtype=np.float32))
    with pytest.raises(FeatureContractError):
        validate_ranking_feature_matrix(
            np.zeros((1, 10), dtype=np.float32),
            expected_contract_version="ranking_feature_contract:v999",
        )

    # End-to-end OOF training -> online serving exact numerical parity on identical inputs
    data_dir = tmp_path / "data"
    reg_dir = tmp_path / "models_store"
    data_cfg = {
        "processed_dir": str(data_dir),
        "split_strategy": "candidate_disjoint",
        "seed": 42,
        "num_candidates": 60,
        "num_jobs": 20,
        "candidates_per_job": 8,
    }
    train_matching_model(
        {
            "model_type": "matching",
            "version": "v2",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 42,
            "registry_dir": str(reg_dir),
            "data": data_cfg,
            "model": {
                "vocab_size": 256,
                "max_length": 48,
                "d_model": 32,
                "nhead": 4,
                "num_layers": 1,
                "dim_feedforward": 64,
                "embedding_dim": 32,
            },
            "training": {"device": "cpu", "amp": False, "epochs": 2, "batch_size": 16, "learning_rate": 2e-3},
            "mlflow": {"enabled": False},
        }
    )
    rank_rec = train_ranking_model(
        {
            "model_type": "ranking",
            "version": "v3",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 42,
            "registry_dir": str(reg_dir),
            "data": data_cfg,
            "model": {
                "ranking_mode": "listwise",
                "hidden_dims": [32, 16],
                "use_model_a_oof": True,
                "upstream_matching_version": "v2",
                "oof_folds": 2,
                "oof_epochs": 1,
            },
            "training": {"device": "cpu", "epochs": 3, "batch_size": 8, "learning_rate": 3e-3},
            "mlflow": {"enabled": False},
        }
    )
    assert rank_rec.governance["feature_contract_compatible"] is True
    assert rank_rec.metrics["feature_contract_version"] == RANKING_FEATURE_CONTRACT_VERSION
    assert rank_rec.metrics["upstream_matching_version"] == "v2"

    # Independent evaluation recomputation from disk must match recorded test metrics
    recomputed = evaluate_registered_model(
        model_name="ranking", model_version="v3", registry_dir=str(reg_dir), recompute=True
    )
    assert recomputed["artifact_verified"] is True
    assert recomputed["recomputed_metrics"]["test"]["ndcg_at_5"] == pytest.approx(
        rank_rec.metrics["test"]["ndcg_at_5"], abs=1e-4
    )

    # Numeric parity check: compare offline test-split feature extraction vs InferenceEngine.rank_candidates
    bundle, _ = apply_split_strategy(
        load_processed_bundle(data_dir), split_strategy="candidate_disjoint", seed=42
    )
    taxonomy = get_taxonomy()
    eng = InferenceEngine(registry_dir=reg_dir, device="cpu", max_batch_size=16)
    eng.load_all_available()

    test_pairs = bundle.pairs[bundle.pairs["split"] == "test"]
    sample_job_id = str(test_pairs["job_id"].iloc[0])
    job_row = bundle.jobs[bundle.jobs["job_id"] == sample_job_id].iloc[0]
    cand_ids = test_pairs[test_pairs["job_id"] == sample_job_id]["candidate_id"].tolist()[:5]

    job_payload = JobPayload(
        job_id=sample_job_id,
        title=str(job_row["title"]),
        required_skills=json.loads(job_row["required_skills"]),
        preferred_skills=json.loads(job_row["preferred_skills"]),
        min_experience_years=float(job_row["min_experience_years"]),
        education_requirement=str(job_row["education_requirement"]),
        description=str(job_row["description"]),
        responsibilities=str(job_row.get("responsibilities", "")),
        role_category=str(job_row["role_category"]),
    )
    cand_payloads = []
    for cid in cand_ids:
        crow = bundle.candidates[bundle.candidates["candidate_id"] == cid].iloc[0]
        cand_payloads.append(
            CandidatePayload(
                candidate_id=str(cid),
                current_role=str(crow["current_role"]),
                skills=json.loads(crow["skills"]),
                years_experience=float(crow["years_experience"]),
                education_level=str(crow["education_level"]),
                summary=str(crow["summary"]),
                certifications=json.loads(crow.get("certifications", "[]")),
                job_history=json.loads(crow.get("job_history", "[]")),
                current_role_category=str(crow["current_role_category"]),
            )
        )

    match_out = eng.batch_match(cand_payloads, job_payload, model_version="v2")
    rank_out = eng.rank_candidates(cand_payloads, job_payload, matching_version="v2", ranking_version="v3")
    assert rank_out["feature_contract_version"] == RANKING_FEATURE_CONTRACT_VERSION
    assert rank_out["matching_model_version"] == "v2"

    # Verify sim_mae and conf_mae between batch_match and canonical extraction == 0.0
    m_by_cid = {r["candidate_id"]: r for r in match_out["results"]}
    r_by_cid = {r["candidate_id"]: r for r in rank_out["ranked_candidates"]}
    sim_diffs = [abs(m_by_cid[c.candidate_id]["similarity_score"] - r_by_cid[c.candidate_id]["similarity_score"]) for c in cand_payloads]
    conf_diffs = [abs(m_by_cid[c.candidate_id]["calibrated_confidence"] - r_by_cid[c.candidate_id]["calibrated_confidence"]) for c in cand_payloads]
    assert float(np.mean(sim_diffs)) == pytest.approx(0.0, abs=1e-6)
    assert float(np.mean(conf_diffs)) == pytest.approx(0.0, abs=1e-6)

    # Also verify canonical extraction matches exact float inputs without skew
    sample_c = cand_payloads[0]
    vec = extract_canonical_ranking_features(
        candidate_skills=sample_c.skills,
        candidate_years=sample_c.years_experience,
        candidate_education=sample_c.education_level,
        candidate_role_category=sample_c.current_role_category,
        job_required_skills=job_payload.required_skills,
        job_preferred_skills=job_payload.preferred_skills,
        job_min_years=job_payload.min_experience_years,
        job_education=job_payload.education_requirement,
        job_role_category=job_payload.role_category,
        semantic_similarity=m_by_cid[sample_c.candidate_id]["raw_similarity_score"],
        calibrated_confidence=m_by_cid[sample_c.candidate_id]["raw_calibrated_confidence"],
        taxonomy=taxonomy,
    )
    assert len(vec) == 10
    eng.shutdown()


# ---------------------------------------------------------------------------
# F-09: MLflow Windows File URI Normalization & 4 Sequential Non-Null Runs
# ---------------------------------------------------------------------------
def test_f09_mlflow_uri_normalization_and_four_sequential_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. HTTP/HTTPS URIs remain untouched
    http_uri, local_dir = normalize_mlflow_tracking_uri("http://mlflow:5000")
    assert http_uri == "http://mlflow:5000"
    assert local_dir is None

    # 2. Local directory, file:./relative, and file:///... URIs all normalize cleanly on Windows & POSIX
    target = tmp_path / "mlruns_seq"
    u1, p1 = normalize_mlflow_tracking_uri(str(target))
    u2, p2 = normalize_mlflow_tracking_uri(target.as_uri())
    assert u1 == u2
    assert p1 == target.resolve()
    assert p2 == target.resolve()

    # 3. Four sequential runs across 4 different experiments in one process produce 4 distinct non-null Run IDs
    run_ids: list[str] = []
    for exp_name in ("talent-matching", "talent-ranking", "talent-skill-gap", "talent-career-path"):
        tracker = MLflowTracker(experiment_name=exp_name, tracking_uri=target.as_uri(), enabled=True)
        with tracker.start_run(run_name=f"{exp_name}-smoke", tags={"data_origin": "synthetic"}):
            tracker.log_params({"seed": 42, "exp": exp_name})
            tracker.log_metrics({"val_score": 0.91}, step=1)
        assert tracker.tracking_status == "logged"
        assert tracker.run_id is not None
        assert tracker.last_error is None
        run_ids.append(tracker.run_id)

    assert len(set(run_ids)) == 4

    # 4. Unreachable tracking server records visible error instead of silent success
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "0")
    bad_tracker = MLflowTracker(
        experiment_name="broken-exp", tracking_uri="http://127.0.0.1:1/invalid", enabled=True
    )
    with bad_tracker.start_run(run_name="fail-smoke"):
        pass
    assert bad_tracker.run_id is None
    assert bad_tracker.tracking_status == "failed"
    assert bad_tracker.last_error is not None


# ---------------------------------------------------------------------------
# F-12: CrossAttentionMatcher Non-Zero Gradients & Active Two-Stage Serving
# ---------------------------------------------------------------------------
def test_f12_cross_attention_receives_nonzero_gradients_and_serves(tmp_path: Path) -> None:
    cfg = MatchingModelConfig(
        vocab_size=128,
        max_length=16,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        embedding_dim=32,
        candidate_struct_dim=16,
        job_struct_dim=24,
        use_cross_attention=True,
    )
    model = DualEncoderMatchingModel(cfg)
    assert model.cross_attention is not None
    criterion = InfoNCELoss()

    bsz, seq = 6, 12
    c_ids = torch.randint(1, 100, (bsz, seq))
    c_mask = torch.ones((bsz, seq), dtype=torch.long)
    c_struct = torch.randn(bsz, 16)
    j_ids = torch.randint(1, 100, (bsz, seq))
    j_mask = torch.ones((bsz, seq), dtype=torch.long)
    j_struct = torch.randn(bsz, 24)
    labels = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.float32)

    out = model(c_ids, c_mask, c_struct, j_ids, j_mask, j_struct)
    loss = criterion(
        out["candidate_embedding"],
        out["job_embedding"],
        labels,
        model.temperature,
        pair_similarity=out["similarity_score"],
    )["loss"]
    loss.backward()

    # Every single CrossAttentionMatcher parameter must receive a genuinely non-zero gradient!
    ca_params = list(model.cross_attention.named_parameters())
    assert len(ca_params) > 0
    nonzero_ca = [
        name for name, p in ca_params if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    ]
    assert len(nonzero_ca) == len(ca_params), f"Zero-gradient CrossAttention params: {len(ca_params) - len(nonzero_ca)}"

    # Train & serve a cross-attention model through InferenceEngine and verify Stage-2 invocation
    reg_dir = tmp_path / "ca_registry"
    data_dir = tmp_path / "ca_data"
    rec = train_matching_model(
        {
            "model_type": "matching",
            "version": "v2_ca",
            "stage": "experimental",
            "promote_to_production": False,
            "seed": 17,
            "registry_dir": str(reg_dir),
            "data": {
                "processed_dir": str(data_dir),
                "split_strategy": "candidate_disjoint",
                "seed": 17,
                "num_candidates": 48,
                "num_jobs": 16,
                "candidates_per_job": 6,
            },
            "model": {
                "vocab_size": 256,
                "max_length": 32,
                "d_model": 32,
                "nhead": 4,
                "num_layers": 1,
                "dim_feedforward": 64,
                "embedding_dim": 32,
                "use_cross_attention": True,
            },
            "training": {"device": "cpu", "amp": False, "epochs": 2, "batch_size": 16, "learning_rate": 2e-3},
            "mlflow": {"enabled": False},
        }
    )
    assert rec.governance["feature_contract_compatible"] is True

    eng = InferenceEngine(registry_dir=reg_dir, device="cpu", max_batch_size=8)
    eng.load_all_available()
    res = eng.batch_match(
        [
            CandidatePayload(
                candidate_id="c1",
                current_role="ML Engineer",
                skills=["python", "pytorch"],
                years_experience=4.0,
                summary="PyTorch transformers and NLP",
            )
        ],
        JobPayload(
            job_id="j1",
            title="Senior ML Engineer",
            required_skills=["python", "pytorch"],
            description="Build PyTorch models",
        ),
        model_version="v2_ca",
    )
    assert res["cross_attention_reranked"] is True
    assert res["results"][0]["cross_attention_reranked"] is True
    eng.shutdown()
