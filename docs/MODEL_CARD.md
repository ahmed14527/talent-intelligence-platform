# Model Cards — Talent Intelligence Platform

> **CRITICAL TRANSPARENCY NOTICE**: All v1 models currently registered in `models_store/` were trained and evaluated on the deterministic synthetic benchmark dataset (`syn-s42-32f433896a`, `data_origin="synthetic"`). Metrics below verify architecture correctness, convergence, calibration, and pipeline integrity — **they do NOT measure real-world hiring accuracy, fairness, or production recruiting performance.**

---

## Model A: Candidate-Job Semantic Matching (`matching:v1`)
- **Architecture**: Custom PyTorch Dual-Encoder (`DualEncoderMatchingModel`) combining a 2-layer pre-LayerNorm Transformer text encoder (`d_model=128, nhead=4, d_ff=256`, WordPiece subword tokenizer) with structured domain feature MLPs, L2-normalized 128-d projection heads, optional `CrossAttentionMatcher`, and a monotonic `PlattCalibrationHead`.
- **Training Objective**: Symmetric contrastive InfoNCE loss + semi-hard negative mining (`hard_negative_weight=0.35, top_k=4`) + learnable temperature (`final T=0.0712`) + binary contrastive BCE.
- **Calibration**: Platt logistic calibration head fit exclusively on the held-out validation split against binary semantic match labels (`calibration_target="binary_semantic_match_validation_split"`). Raw cosine similarity is returned separately and never misrepresented as a probability.
- **Provenance**: Dataset `syn-s42-32f433896a` (992 train / 208 val / 240 test pairs; strict `job_id` group split), seed `42`, early-stopped at epoch 11, MLflow Run ID `af7c0e6498414753a9a72cd1a165973a`, SHA-256 `431686e6...730f143`.

### Verified Test Metrics (`data_origin="synthetic"`, unseen `job_id`s)
| Metric | Validation | Test |
| :--- | :---: | :---: |
| ROC-AUC | 0.9877 | **0.9788** |
| PR-AUC | 0.9536 | **0.9442** |
| F1 | 0.9577 | **0.9455** |
| Accuracy | 0.9712 | **0.9625** |
| Brier Score (lower is better) | 0.0286 | **0.0402** |
| ECE (10-bin calibration error) | 0.0329 | **0.0463** |
| Retrieval NDCG@5 / NDCG@10 | — | **0.9415 / 0.9342** |
| Retrieval MRR / MAP | — | **1.0000 / 0.9721** |
| Precision@5 / Recall@5 | — | **0.9600 / 0.9063** |

---

## Model B: Candidate Learning-to-Rank (`ranking:v1`)
- **Architecture**: `CandidateRankerNet` — residual-gated MLP (`[64, 32]`, LayerNorm, GELU, Dropout) over 10 configurable matching/skill/experience/education/role features with input-gradient feature attribution. Supports `pointwise`, `pairwise` (RankNet), and `listwise` (ListNet) losses; v1 trained with **ListNet listwise loss**.
- **Classical Baseline**: Reproducible `GradientBoostingRegressor` (`ClassicalRankingBaseline`, seed `42`) evaluated on the exact same leak-free test split.

### Verified Test Metrics vs. Classical Baseline (`data_origin="synthetic"`)
| Metric | PyTorch Listwise Ranker (`ranking:v1`) | Classical GBDT Baseline |
| :--- | :---: | :---: |
| NDCG@5 | **0.9967** | **0.9989** |
| NDCG@10 | **0.9957** | **0.9979** |
| MRR | **1.0000** | **1.0000** |
| MAP | **1.0000** | **1.0000** |
| Precision@5 / Recall@5 | **0.9600 / 0.9063** | **0.9600 / 0.9063** |
| Precision@10 / Recall@10 | **0.5400 / 1.0000** | **0.5400 / 1.0000** |

*Engineering Note*: On structured tabular synthetic features, the GBDT baseline slightly outperforms the compact neural ranker (+0.0022 NDCG@5). The neural ranker's advantages emerge when integrating dense neural interaction features, online gradient attributions, and end-to-end differentiable fine-tuning on real multi-modal hiring corpora.

---

## Model C: Skill Gap Prediction & Transferability (`skill_gap:v1`)
- **Architecture**: Multi-head PyTorch `SkillGapPredictorNet` (`hidden_dim=128`) predicting per-skill gap probability, job-contextual importance score, and transferability readiness across the 64-skill ESCO/O*NET-aligned taxonomy.
- **Grounded Transferability Guard**: At inference, transferable skill suggestions are filtered strictly through explicit taxonomy edges (`data/taxonomy/talent_taxonomy.json`) so unsupported skill relationships are never fabricated.
- **Verified Test Metrics (`data_origin="synthetic"`)**: Micro-F1 = **0.8264**, Mean AP = **0.8925**, Recall@5 = **0.6830**, Importance MAE = **0.0509**, Transferability MAE = **0.0969**.

---

## Model D: Career Path Recommender (`career_path:v1`)
- **Architecture**: Multi-label PyTorch `CareerPathRecommenderNet` combining learned current-role embeddings, education embeddings, multi-hot normalized skills, and experience/history depth to score 14 O*NET-coded occupation families.
- **Verified Test Metrics (`data_origin="synthetic"`)**: Micro-F1 = **0.9608**, Mean AP = **0.9372**, Recall@3 = **0.8983**, Recall@5 = **0.9865**.
- **Score Semantics**: Outputs `recommendation_score` with explicit `is_hiring_probability: false`. Scores represent skill/trajectory affinity within occupational transition graphs, NOT probabilities of employment or hiring outcomes.

---

## Intended Use, Biases & Ethical Constraints
- **Intended Use**: Decision-support tooling for recruiters and talent analysts (human-in-the-loop review required).
- **Prohibited Use**: Fully automated candidate rejection without human oversight or fairness auditing.
- **Bias Risks**: Real-world resume corpora frequently encode historical gender, age, educational prestige, and career-gap biases. Organizations deploying models trained on proprietary data MUST perform subgroup fairness evaluations before production rollout.
