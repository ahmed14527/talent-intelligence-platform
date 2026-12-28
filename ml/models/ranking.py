"""MODEL B: Learning-to-Rank Candidate Ranking (Pointwise, Pairwise, Listwise + Classical Baseline)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingRegressor

RANKING_FEATURE_NAMES: tuple[str, ...] = (
    "semantic_similarity",
    "calibrated_confidence",
    "req_skill_overlap",
    "pref_skill_overlap",
    "transferable_ratio",
    "experience_fit",
    "education_fit",
    "role_alignment",
    "experience_ratio",
    "skill_count_norm",
)


@dataclass
class RankingModelConfig:
    num_features: int = len(RANKING_FEATURE_NAMES)
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.15
    ranking_mode: Literal["pointwise", "pairwise", "listwise"] = "listwise"
    feature_names: tuple[str, ...] = RANKING_FEATURE_NAMES

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        data["feature_names"] = list(self.feature_names)
        return data


class CandidateRankerNet(nn.Module):
    """PyTorch Learning-to-Rank scoring network with input normalization and residual gating."""

    def __init__(self, config: RankingModelConfig) -> None:
        super().__init__()
        self.config = config
        self.input_norm = nn.LayerNorm(config.num_features)

        layers: list[nn.Module] = []
        in_dim = config.num_features
        for h_dim in config.hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                ]
            )
            in_dim = h_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)
        # Skip linear connection gives strong gradient flow and interpretable base weights
        self.linear_skip = nn.Linear(config.num_features, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Accept [B, F] or [B, L, F] tensors and return scores [B] or [B, L]."""
        x = self.input_norm(features)
        h = self.mlp(x)
        scores: torch.Tensor = self.head(h) + 0.35 * self.linear_skip(x)
        return scores.squeeze(-1)

    def feature_contributions(self, features: torch.Tensor) -> torch.Tensor:
        """Compute input-gradient attribution per feature for explainability."""
        feat = features.detach().clone().requires_grad_(True)
        scores = self.forward(feat)
        grads = torch.autograd.grad(scores.sum(), feat, create_graph=False)[0]
        return (grads * feat).detach()


class PointwiseRankingLoss(nn.Module):
    """Pointwise MSE loss against normalized graded relevance targets in [0, 1]."""

    def forward(
        self, scores: torch.Tensor, relevance_grades: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        targets = relevance_grades.float() / 3.0
        preds = torch.sigmoid(scores)
        diff = (preds - targets) ** 2
        if mask is not None:
            m = mask.float()
            return (diff * m).sum() / m.sum().clamp(min=1.0)
        return diff.mean()


class PairwiseRankingLoss(nn.Module):
    """RankNet pairwise logistic loss over all valid pairs (i, j) with y_i > y_j per job group."""

    def __init__(self, sigma: float = 1.0) -> None:
        super().__init__()
        self.sigma = sigma

    def forward(
        self, scores: torch.Tensor, relevance_grades: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # scores, relevance_grades, mask: [B, L]
        s_diff = scores.unsqueeze(2) - scores.unsqueeze(1)  # [B, L, L]
        y_diff = relevance_grades.unsqueeze(2) - relevance_grades.unsqueeze(1)
        valid_pairs = (y_diff > 0) & mask.unsqueeze(2).bool() & mask.unsqueeze(1).bool()
        if not valid_pairs.any():
            return torch.zeros((), device=scores.device, requires_grad=True)
        pair_loss = F.softplus(-self.sigma * s_diff[valid_pairs])
        return pair_loss.mean()


class ListwiseRankingLoss(nn.Module):
    """ListNet cross-entropy loss over softmax relevance distribution per job group."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self, scores: torch.Tensor, relevance_grades: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # Mask padded positions
        bool_mask = mask.bool()
        masked_scores = scores.masked_fill(~bool_mask, -1e4)
        masked_targets = relevance_grades.float().masked_fill(~bool_mask, -1e4)

        pred_log_probs = F.log_softmax(masked_scores / self.temperature, dim=-1)
        target_probs = F.softmax(masked_targets, dim=-1)
        # Zero out masked positions before summing
        loss_per_list = -(target_probs * pred_log_probs * bool_mask.float()).sum(dim=-1)
        valid_lists = bool_mask.any(dim=-1).float()
        return (loss_per_list * valid_lists).sum() / valid_lists.sum().clamp(min=1.0)


def build_ranking_loss(mode: str) -> nn.Module:
    if mode == "pointwise":
        return PointwiseRankingLoss()
    if mode == "pairwise":
        return PairwiseRankingLoss()
    if mode == "listwise":
        return ListwiseRankingLoss()
    raise ValueError(f"Unsupported ranking mode: {mode}")


class ClassicalRankingBaseline:
    """Reproducible scikit-learn Gradient Boosting baseline for apples-to-apples LTR benchmarking."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.06,
            random_state=random_state,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> ClassicalRankingBaseline:
        self.model.fit(x_train, y_train)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float32)
