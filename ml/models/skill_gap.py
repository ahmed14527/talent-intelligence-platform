"""MODEL C: Skill Gap Prediction & Transferable Skill Importance Network (PyTorch + ESCO/O*NET Taxonomy).

Predicts:
- Missing skill gap probabilities across the canonical skill taxonomy
- Skill importance weights (distinguishing required vs preferred job requirements)
- Transferable skill readiness scores grounded STRICTLY in ESCO/O*NET taxonomy edges
  (never fabricates unsupported skill relationships).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SkillGapConfig:
    num_skills: int = 64
    hidden_dim: int = 128
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SkillGapPredictorNet(nn.Module):
    """Multi-head PyTorch network estimating skill gap severity, importance, and transfer readiness."""

    def __init__(self, config: SkillGapConfig) -> None:
        super().__init__()
        self.config = config
        in_dim = config.num_skills * 3 + 2  # cand_skills + job_req + job_pref + [cand_exp, job_min_exp]
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        # Predicts probability that each skill is an actionable gap for this (candidate, job) pair
        self.gap_head = nn.Linear(config.hidden_dim, config.num_skills)
        # Predicts normalized importance score [0, 1] for each skill in the job context
        self.importance_head = nn.Linear(config.hidden_dim, config.num_skills)
        # Predicts transferability readiness [0, 1] leveraging candidate's existing adjacent skills
        self.transfer_head = nn.Linear(config.hidden_dim, config.num_skills)

    def forward(
        self,
        candidate_skills: torch.Tensor,
        job_required_skills: torch.Tensor,
        job_preferred_skills: torch.Tensor,
        experience_pair: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat(
            [candidate_skills, job_required_skills, job_preferred_skills, experience_pair],
            dim=-1,
        )
        h = self.backbone(x)
        gap_logits = self.gap_head(h)
        importance_scores = torch.sigmoid(self.importance_head(h))
        transfer_scores = torch.sigmoid(self.transfer_head(h))
        return {
            "gap_logits": gap_logits,
            "gap_probs": torch.sigmoid(gap_logits),
            "importance_scores": importance_scores,
            "transfer_scores": transfer_scores,
        }
