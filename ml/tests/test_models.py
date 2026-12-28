"""Unit tests for all 4 PyTorch architectures: shapes, forward/backward, losses, gradients, and CPU/GPU compatibility."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from ml.models.career_path import CareerPathConfig, CareerPathRecommenderNet
from ml.models.matching import DualEncoderMatchingModel, InfoNCELoss, MatchingModelConfig
from ml.models.ranking import (
    CandidateRankerNet,
    ListwiseRankingLoss,
    PairwiseRankingLoss,
    PointwiseRankingLoss,
    RankingModelConfig,
)
from ml.models.skill_gap import SkillGapConfig, SkillGapPredictorNet


@pytest.mark.parametrize("use_cross_attention", [False, True])
def test_matching_model_shapes_and_gradients(use_cross_attention: bool) -> None:
    cfg = MatchingModelConfig(
        vocab_size=256,
        max_length=32,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        embedding_dim=32,
        candidate_struct_dim=20,
        job_struct_dim=38,
        use_cross_attention=use_cross_attention,
    )
    model = DualEncoderMatchingModel(cfg)
    criterion = InfoNCELoss(hard_negative_weight=0.35, hard_negative_top_k=2)

    bsz, seq = 6, 16
    c_ids = torch.randint(1, 255, (bsz, seq))
    c_mask = torch.ones((bsz, seq), dtype=torch.long)
    c_struct = torch.rand((bsz, 20))
    j_ids = torch.randint(1, 255, (bsz, seq))
    j_mask = torch.ones((bsz, seq), dtype=torch.long)
    j_struct = torch.rand((bsz, 38))
    labels = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.float32)

    out = model(c_ids, c_mask, c_struct, j_ids, j_mask, j_struct)
    assert out["candidate_embedding"].shape == (bsz, 32)
    assert out["job_embedding"].shape == (bsz, 32)
    assert out["similarity_score"].shape == (bsz,)
    assert out["calibrated_confidence"].shape == (bsz,)
    assert torch.all((out["calibrated_confidence"] >= 0.0) & (out["calibrated_confidence"] <= 1.0))

    # Embeddings must be L2-normalized
    norms = torch.norm(out["candidate_embedding"], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    loss_dict = criterion(out["candidate_embedding"], out["job_embedding"], labels, model.temperature)
    loss_dict["loss"].backward()

    grad_count = sum(
        1 for p in model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert grad_count > 10


def test_matching_platt_calibration_monotonicity() -> None:
    cfg = MatchingModelConfig(vocab_size=64, max_length=16, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, embedding_dim=16, candidate_struct_dim=10, job_struct_dim=18)
    model = DualEncoderMatchingModel(cfg)
    sims = torch.tensor([-0.8, -0.4, -0.1, 0.2, 0.5, 0.85])
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    loss = model.calibration.fit_validation(sims, labels, steps=150)
    assert loss < 0.4
    probs = model.calibration(sims).detach()
    # Strictly monotonic with similarity
    assert torch.all(probs[1:] >= probs[:-1])


@pytest.mark.parametrize(
    ("mode", "loss_cls"),
    [
        ("pointwise", PointwiseRankingLoss),
        ("pairwise", PairwiseRankingLoss),
        ("listwise", ListwiseRankingLoss),
    ],
)
def test_ranking_model_all_three_losses(
    mode: Literal["pointwise", "pairwise", "listwise"], loss_cls: type
) -> None:
    cfg = RankingModelConfig(num_features=10, hidden_dims=(32, 16), ranking_mode=mode)
    model = CandidateRankerNet(cfg)
    criterion = loss_cls()

    feats = torch.randn((4, 8, 10))
    grades = torch.tensor(
        [
            [3, 2, 1, 0, 2, 0, 1, 0],
            [0, 1, 3, 2, 0, 1, 0, 0],
            [2, 2, 1, 0, 0, 0, 0, 0],
            [3, 0, 1, 2, 3, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    mask = torch.ones((4, 8), dtype=torch.bool)
    mask[2, 5:] = False

    scores = model(feats)
    assert scores.shape == (4, 8)
    loss = criterion(scores, grades, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_skill_gap_model_forward_and_backward() -> None:
    cfg = SkillGapConfig(num_skills=32, hidden_dim=48)
    model = SkillGapPredictorNet(cfg)
    c_sk = torch.randint(0, 2, (5, 32)).float()
    j_req = torch.randint(0, 2, (5, 32)).float()
    j_pref = torch.randint(0, 2, (5, 32)).float()
    exp = torch.rand((5, 2))

    out = model(c_sk, j_req, j_pref, exp)
    assert out["gap_probs"].shape == (5, 32)
    assert out["importance_scores"].shape == (5, 32)
    assert out["transfer_scores"].shape == (5, 32)

    loss = out["gap_logits"].pow(2).mean() + out["importance_scores"].mean() + out["transfer_scores"].mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_career_path_model_forward_and_backward() -> None:
    cfg = CareerPathConfig(num_skills=32, num_roles=14, hidden_dim=48)
    model = CareerPathRecommenderNet(cfg)
    sk = torch.randint(0, 2, (6, 32)).float()
    role_idx = torch.randint(0, 14, (6,))
    edu_idx = torch.randint(0, 5, (6,))
    num = torch.rand((6, 2))

    out = model(sk, role_idx, edu_idx, num)
    assert out["recommendation_scores"].shape == (6, 14)
    assert torch.all((out["recommendation_scores"] >= 0.0) & (out["recommendation_scores"] <= 1.0))
    out["logits"].pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime not installed in local CPU wheel")
def test_gpu_compatibility() -> None:
    cfg = RankingModelConfig(num_features=10, hidden_dims=(16,))
    model = CandidateRankerNet(cfg).to("cuda")
    x = torch.randn((2, 10), device="cuda")
    y = model(x)
    assert y.device.type == "cuda"
