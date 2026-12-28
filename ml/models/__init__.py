"""Custom PyTorch neural architectures for Talent Intelligence Platform."""

from ml.models.career_path import CareerPathConfig, CareerPathRecommenderNet
from ml.models.matching import (
    DualEncoderMatchingModel,
    InfoNCELoss,
    MatchingModelConfig,
    PlattCalibrationHead,
)
from ml.models.ranking import (
    CandidateRankerNet,
    ClassicalRankingBaseline,
    ListwiseRankingLoss,
    PairwiseRankingLoss,
    PointwiseRankingLoss,
    RankingModelConfig,
)
from ml.models.skill_gap import SkillGapConfig, SkillGapPredictorNet

__all__ = [
    "MatchingModelConfig",
    "DualEncoderMatchingModel",
    "InfoNCELoss",
    "PlattCalibrationHead",
    "RankingModelConfig",
    "CandidateRankerNet",
    "PointwiseRankingLoss",
    "PairwiseRankingLoss",
    "ListwiseRankingLoss",
    "ClassicalRankingBaseline",
    "SkillGapConfig",
    "SkillGapPredictorNet",
    "CareerPathConfig",
    "CareerPathRecommenderNet",
]
