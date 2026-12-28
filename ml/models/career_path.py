"""MODEL D: Multi-Label Career Path Recommendation Network (PyTorch).

Inputs:
- Current role category index
- Multi-hot normalized skills
- Years of experience
- Education level index
- Career history depth

Outputs:
- Multi-label role recommendation scores (strictly labeled as career path recommendation
  relevance scores, NOT probabilities of being hired).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class CareerPathConfig:
    num_skills: int = 64
    num_roles: int = 14
    num_education_levels: int = 5
    role_emb_dim: int = 24
    edu_emb_dim: int = 8
    hidden_dim: int = 128
    dropout: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CareerPathRecommenderNet(nn.Module):
    """Multi-label neural recommender predicting plausible next/lateral career path categories."""

    def __init__(self, config: CareerPathConfig) -> None:
        super().__init__()
        self.config = config
        self.role_embedding = nn.Embedding(config.num_roles + 1, config.role_emb_dim)
        self.edu_embedding = nn.Embedding(config.num_education_levels, config.edu_emb_dim)

        in_dim = config.num_skills + config.role_emb_dim + config.edu_emb_dim + 2  # + years_exp, history_len
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.LayerNorm(config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.role_head = nn.Linear(config.hidden_dim // 2, config.num_roles)

    def forward(
        self,
        skill_vec: torch.Tensor,
        current_role_idx: torch.Tensor,
        education_idx: torch.Tensor,
        numeric_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        role_e = self.role_embedding(current_role_idx.clamp(0, self.config.num_roles))
        edu_e = self.edu_embedding(education_idx.clamp(0, self.config.num_education_levels - 1))
        x = torch.cat([skill_vec, role_e, edu_e, numeric_features], dim=-1)
        h = self.encoder(x)
        logits = self.role_head(h)
        return {
            "logits": logits,
            "recommendation_scores": torch.sigmoid(logits),
        }
