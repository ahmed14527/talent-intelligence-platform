"""MODEL A: Candidate-Job Semantic Matching (PyTorch Dual-Encoder + Optional Cross-Attention).

Implements:
- Transformer-based text encoder with masked attention pooling
- Separate Candidate and Job structured+text representation encoders
- L2-normalized projection heads
- Optional multi-head cross-attention matching scorer
- Contrastive InfoNCE loss with in-batch negatives, hard negative mining, and configurable temperature
- Platt / logistic calibration head trained separately on validation split so raw cosine
  similarity is NEVER misrepresented as a calibrated probability.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MatchingModelConfig:
    vocab_size: int = 2048
    max_length: int = 128
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.15
    embedding_dim: int = 128
    candidate_struct_dim: int = 67  # skill_vocab + numeric features
    job_struct_dim: int = 130  # required_skills + preferred_skills + numeric features
    temperature: float = 0.07
    learnable_temperature: bool = True
    use_cross_attention: bool = False
    hard_negative_weight: float = 0.35
    hard_negative_top_k: int = 4
    backbone_type: str = "custom_transformer"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TalentTransformerEncoder(nn.Module):
    """Compact pre-LayerNorm PyTorch Transformer encoder with masked attention pooling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        max_length: int,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_length, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.attn_pool = nn.Linear(d_model, 1)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pooled_vector [B, D], token_states [B, L, D])."""
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.emb_dropout(self.emb_norm(x))

        key_padding_mask = attention_mask == 0
        # Ensure at least one token is unmasked per row to avoid NaN in MultiheadAttention
        all_masked = key_padding_mask.all(dim=1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked, 0] = False

        token_states = self.encoder(x, src_key_padding_mask=key_padding_mask)

        # Masked attention pooling
        attn_logits = self.attn_pool(token_states).squeeze(-1)
        attn_logits = attn_logits.masked_fill(key_padding_mask, -1e4)
        attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = torch.sum(token_states * attn_weights, dim=1)
        return pooled, token_states


class RepresentationBranch(nn.Module):
    """Fuses Transformer text representation with structured domain features into an L2-normalized embedding."""

    def __init__(self, d_model: int, struct_dim: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.struct_encoder = nn.Sequential(
            nn.Linear(struct_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.projection = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, embedding_dim),
        )

    def forward(self, text_repr: torch.Tensor, struct_features: torch.Tensor) -> torch.Tensor:
        struct_repr = self.struct_encoder(struct_features)
        fused = torch.cat([text_repr, struct_repr], dim=-1)
        projected = self.projection(fused)
        return F.normalize(projected, p=2, dim=-1)


class CrossAttentionMatcher(nn.Module):
    """Optional cross-attention interaction head between candidate and job token states."""

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.cand_to_job = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.job_to_cand = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model * 2)
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        cand_tokens: torch.Tensor,
        cand_mask: torch.Tensor,
        job_tokens: torch.Tensor,
        job_mask: torch.Tensor,
    ) -> torch.Tensor:
        c_pad = cand_mask == 0
        j_pad = job_mask == 0
        c_ctx, _ = self.cand_to_job(cand_tokens, job_tokens, job_tokens, key_padding_mask=j_pad)
        j_ctx, _ = self.job_to_cand(job_tokens, cand_tokens, cand_tokens, key_padding_mask=c_pad)
        c_mean = (c_ctx * cand_mask.unsqueeze(-1)).sum(dim=1) / cand_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        j_mean = (j_ctx * job_mask.unsqueeze(-1)).sum(dim=1) / job_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        fused = self.norm(torch.cat([c_mean, j_mean], dim=-1))
        return torch.tanh(self.scorer(fused).squeeze(-1))


class PlattCalibrationHead(nn.Module):
    """Monotonic logistic calibrator mapping raw cosine similarity -> calibrated confidence in [0, 1].

    Fit exclusively on the held-out validation split against binary match labels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(4.0))
        self.bias = nn.Parameter(torch.tensor(-1.0))

    def forward(self, raw_similarity: torch.Tensor) -> torch.Tensor:
        # Enforce positive slope so confidence is monotonically increasing with similarity
        pos_scale = F.softplus(self.scale)
        return torch.sigmoid(pos_scale * raw_similarity + self.bias)

    def fit_validation(
        self,
        similarities: torch.Tensor,
        labels: torch.Tensor,
        steps: int = 200,
        lr: float = 0.05,
    ) -> float:
        """Fit calibration parameters on validation similarities via BCE loss."""
        sim = similarities.detach().float()
        y = labels.detach().float()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        final_loss = 0.0
        for _ in range(steps):
            optimizer.zero_grad()
            probs = self.forward(sim).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(probs, y)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        return final_loss


class DualEncoderMatchingModel(nn.Module):
    """Model A: Candidate-Job Semantic Matching Network."""

    def __init__(self, config: MatchingModelConfig) -> None:
        super().__init__()
        self.config = config
        self.text_encoder = TalentTransformerEncoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            dim_feedforward=config.dim_feedforward,
            max_length=config.max_length,
            dropout=config.dropout,
        )
        self.candidate_branch = RepresentationBranch(
            d_model=config.d_model,
            struct_dim=config.candidate_struct_dim,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )
        self.job_branch = RepresentationBranch(
            d_model=config.d_model,
            struct_dim=config.job_struct_dim,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )
        self.cross_attention = (
            CrossAttentionMatcher(config.d_model, config.nhead, config.dropout)
            if config.use_cross_attention
            else None
        )
        self.calibration = PlattCalibrationHead()

        init_log_temp = torch.log(torch.tensor(float(config.temperature)))
        if config.learnable_temperature:
            self.log_temperature = nn.Parameter(init_log_temp)
        else:
            self.register_buffer("log_temperature", init_log_temp)

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=0.02, max=1.0)

    def encode_candidate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        struct_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, token_states = self.text_encoder(input_ids, attention_mask)
        emb = self.candidate_branch(pooled, struct_features)
        return emb, token_states

    def encode_job(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        struct_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, token_states = self.text_encoder(input_ids, attention_mask)
        emb = self.job_branch(pooled, struct_features)
        return emb, token_states

    def forward(
        self,
        cand_input_ids: torch.Tensor,
        cand_attention_mask: torch.Tensor,
        cand_struct: torch.Tensor,
        job_input_ids: torch.Tensor,
        job_attention_mask: torch.Tensor,
        job_struct: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cand_emb, cand_tokens = self.encode_candidate(cand_input_ids, cand_attention_mask, cand_struct)
        job_emb, job_tokens = self.encode_job(job_input_ids, job_attention_mask, job_struct)
        raw_similarity = torch.sum(cand_emb * job_emb, dim=-1)

        if self.cross_attention is not None:
            cross_score = self.cross_attention(
                cand_tokens, cand_attention_mask, job_tokens, job_attention_mask
            )
            combined_similarity = 0.7 * raw_similarity + 0.3 * cross_score
        else:
            combined_similarity = raw_similarity

        calibrated_confidence = self.calibration(combined_similarity)
        return {
            "candidate_embedding": cand_emb,
            "job_embedding": job_emb,
            "similarity_score": combined_similarity,
            "cosine_similarity": raw_similarity,
            "calibrated_confidence": calibrated_confidence,
        }


class InfoNCELoss(nn.Module):
    """Symmetric Contrastive InfoNCE loss with in-batch negatives and semi-hard negative mining.

    Supports batches containing both positive pairs (is_match=1) and explicit negative pairs (is_match=0):
    1. On positive pairs in the batch: symmetric InfoNCE across all in-batch candidates/jobs.
    2. Hard negative mining: selects top-k highest-similarity non-matching pairs in the similarity
       matrix and adds a margin-weighted penalty pushing hard negatives below positives.
    3. Binary contrastive BCE supervision on explicit negative pairs to align decision boundary.
    """

    def __init__(
        self,
        hard_negative_weight: float = 0.35,
        hard_negative_top_k: int = 4,
        margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.hard_negative_weight = hard_negative_weight
        self.hard_negative_top_k = hard_negative_top_k
        self.margin = margin

    def forward(
        self,
        cand_emb: torch.Tensor,
        job_emb: torch.Tensor,
        labels: torch.Tensor,
        temperature: torch.Tensor,
        pair_similarity: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Supervise combined similarity (including CrossAttentionMatcher when enabled, F-12)
        pair_sim = pair_similarity if pair_similarity is not None else torch.sum(cand_emb * job_emb, dim=-1)
        bce_loss = F.binary_cross_entropy_with_logits(pair_sim / temperature, labels.float())

        pos_mask = labels > 0.5
        if pos_mask.sum() >= 2:
            pos_c = cand_emb[pos_mask]
            pos_j = job_emb[pos_mask]
            n_pos = pos_c.size(0)
            sim_matrix = torch.matmul(pos_c, pos_j.T)
            logits = sim_matrix / temperature
            targets = torch.arange(n_pos, device=cand_emb.device)
            loss_c2j = F.cross_entropy(logits, targets)
            loss_j2c = F.cross_entropy(logits.T, targets)
            infonce_loss = 0.5 * (loss_c2j + loss_j2c)

            # Hard negative mining from off-diagonal similarities
            eye = torch.eye(n_pos, device=cand_emb.device, dtype=torch.bool)
            off_diag = sim_matrix.masked_fill(eye, -2.0)
            k = min(self.hard_negative_top_k, max(1, n_pos - 1))
            hardest_neg, _ = torch.topk(off_diag, k=k, dim=1)
            pos_diag = torch.diagonal(sim_matrix).unsqueeze(1)
            hard_neg_loss = F.relu(hardest_neg - pos_diag + self.margin).mean()
        else:
            infonce_loss = torch.zeros((), device=cand_emb.device)
            hard_neg_loss = torch.zeros((), device=cand_emb.device)

        total_loss = infonce_loss + 0.5 * bce_loss + self.hard_negative_weight * hard_neg_loss
        return {
            "loss": total_loss,
            "infonce_loss": infonce_loss.detach(),
            "bce_loss": bce_loss.detach(),
            "hard_neg_loss": hard_neg_loss.detach(),
        }
