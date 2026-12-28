# Model Cards — Talent Intelligence Platform

> **CRITICAL GOVERNANCE NOTICE (F-03 REMEDIATION):** All `v1` and `v2` models registered in `models_store/` were trained and evaluated exclusively on synthetic benchmark data (`data_origin="synthetic"`). **ZERO models are currently eligible for or deployed to `production`.** All models remain in `stage="experimental"` under fail-closed registry governance. Metrics below validate neural architecture convergence, calibration isolation, and pipeline reproducibility on synthetic benchmarks — **they do NOT demonstrate real-world hiring accuracy, demographic fairness, or employment probability.**

---

## Model A: Candidate-Job Semantic Matching (`matching:v2`)
- **Lifecycle Stage:** `experimental` (production gate **CLOSED** — `data_origin="synthetic"`).
- **Architecture:** Custom PyTorch `DualEncoderMatchingModel` (2-layer pre-LayerNorm Transformer text encoder `d_model=128, nhead=4, d_ff=256`, domain feature MLPs, L2-normalized `128-d` projections, learnable temperature `T=0.0686`, validation-fit monotonic `PlattCalibrationHead`).
- **Tokenizer Provenance:** `TalentTokenizer` fitted **strictly on unique train-split texts only** (`fitting_corpus_split="train_only"`, SHA-256 `489bd6e5c48db3b430156a0c738a427fbeddfa7415b81d56b517f69562498c21`, `test_unk_rate=9.1e-05`).
- **Training Split & Integrity:** `candidate_disjoint` (`syn-s42-32f433896a`, `split_fingerprint=0b5cab98...3655`, `0` candidate overlap across `train=224 / val=48 / test=48`, `999 / 240 / 201` pairs).
- **Artifact Provenance:** Run ID `matching-v2-36832dd6`, MLflow Run ID `bf53152e16114ed892b8d59031537ace`, Checkpoint SHA-256 `71822bcb02c486ef1d662cae7ebd31098951e3c7961e627a464dad0259ca4de0`, early-stopped at epoch 8 (best epoch 4).
- **Score Semantics:** `calibrated_confidence` represents Platt-calibrated match confidence against synthetic binary rubric labels (`calibration_target="binary_semantic_match_validation_split"`), **NOT** hiring probability.

### Verified Metrics (`data_origin="synthetic"`)
| Metric | Historical `v1` (Leaked) | `v2` Candidate-Disjoint | Job-Disjoint Track | Strict Cold-Start Track |
| :--- | :---: | :---: | :---: | :---: |
| ROC-AUC | 0.9788 | **0.9721** | 0.9907 | **0.9316** |
| PR-AUC | 0.9442 | **0.9328** | 0.9653 | **0.9165** |
| Precision / Recall | — | **0.9054 / 0.9306** | 0.9714 / 0.9855 | **0.8889 / 0.8000** |
| F1 | 0.9455 | **0.9178** | 0.9784 | **0.8421** |
| Accuracy | 0.9625 | **0.9403** | 0.9856 | **0.8966** |
| Brier Score (lower better) | 0.0402 | **0.0530** | 0.0276 | **0.0873** |
| ECE (10-bin) | 0.0463 | **0.0426** | 0.0682 | **0.1172** |
| Retrieval NDCG@5 | 0.9415 | **0.7947** | 0.9293 | **0.8647** |

---

## Model B: Candidate Learning-to-Rank (`ranking:v2`)
- **Lifecycle Stage:** `experimental` (production gate **CLOSED** — `data_origin="synthetic"` AND `governance.feature_contract_compatible=False` due to unresolved **Audit F-08** training-serving feature skew).
- **Architecture:** `CandidateRankerNet` residual-gated MLP (`[64, 32]`) trained with ListNet listwise loss over 10 features + classical `GradientBoostingRegressor` baseline (`seed=42`).
- **Artifact Provenance:** Run ID `ranking-v2-45a37e5b`, Checkpoint SHA-256 `8b1093319c7be525b1129b1c22d4652fd53e75ee20965b194718d8190a5b998b`, `split_strategy="candidate_disjoint"` (44 evaluable test job groups; 21 excluded `< 2` candidates; 19 excluded `0` positives).
- **Deployment Restriction:** **Offline research / synthetic benchmark ONLY.** Model B trains on a multi-hot skill cosine proxy for features `[0..1]` while online serving supplies Model A embeddings/confidence (F-08). Additionally, features `[2..7]` directly mirror the synthetic rubric generator formula, causing inflated synthetic NDCG (`> 0.99`).

### Verified Metrics (`data_origin="synthetic"`)
| Metric | Historical `v1` (Leaked) | `v2` Candidate-Disjoint (44 groups) | Job-Disjoint (13 groups) | Strict Cold-Start (6 groups) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch NDCG@5 | 0.9967 | **0.9959** | 0.9942 | **0.9919** |
| PyTorch NDCG@10 | 0.9957 | **0.9959** | 0.9979 | **0.9919** |
| Classical GBDT NDCG@5 | 0.9989 | **0.9964** | 0.9787 | **0.9919** |
| PyTorch MRR / MAP | 1.0000 / 1.0000 | **1.0000 / 1.0000** | 1.0000 / 1.0000 | **1.0000 / 0.9722** |

---

## Model C: Skill Gap Prediction & Transferability (`skill_gap:v2`)
- **Lifecycle Stage:** `experimental` (production gate **CLOSED** — `data_origin="synthetic"`).
- **Architecture:** Multi-head `SkillGapPredictorNet` (`hidden_dim=128`) predicting per-skill gap probability, importance, and transferability across 64 taxonomy skills.
- **Artifact Provenance:** Run ID `skill-gap-v2-df214c4f`, Checkpoint SHA-256 `a4cd075239c0b839d9e0e5e3119f1dfa83016dc4ae1274ba9dff9757f805fb9b`, `split_strategy="candidate_disjoint"`.
- **Target Circularity & Hybrid Serving Note:** Synthetic `gap_target = (is_req | is_pref) & ~has_skill` is a deterministic boolean function of the model's multi-hot inputs. At inference, missing-skill membership and transferable edges are explicitly bounded by `data/taxonomy/talent_taxonomy.json` so unsupported skill transfers are never fabricated.

### Verified Metrics (`data_origin="synthetic"`)
| Metric | Historical `v1` | `v2` Candidate-Disjoint | Job-Disjoint Track | Strict Cold-Start Track |
| :--- | :---: | :---: | :---: | :---: |
| Micro-F1 / Macro-F1 | 0.8264 / — | **0.9468 / 0.9309** | 0.8372 / 0.8260 | **0.8253 / 0.8225** |
| Mean AP | 0.8925 | **0.9729** | 0.9134 | **0.9373** |
| Recall@5 / Top-5 Cov | 0.6830 / — | **0.7836 / 0.7812** | 0.7060 / 0.7188 | **0.6858 / 0.6094** |
| Importance / Transfer MAE | 0.0509 / 0.0969 | **0.0300 / 0.1099** | 0.0505 / 0.1038 | **0.0477 / 0.1308** |

---

## Model D: Career Path Recommender (`career_path:v2`)
- **Lifecycle Stage:** `experimental` (production gate **CLOSED** — `data_origin="synthetic"`).
- **Architecture:** Multi-label `CareerPathRecommenderNet` combining role embeddings, education embeddings, multi-hot skills, and numeric career depth across 14 occupation families.
- **Artifact Provenance:** Run ID `career-path-v2-18ee3ae7`, Checkpoint SHA-256 `92f45e44478c17e06b24a195072df93ec10a0222d78f422a27e8d6b8d0a5a365`, `split_strategy="candidate_disjoint"` (`224 / 48 / 48` candidate-disjoint transitions).
- **Score Semantics:** Always returns `is_hiring_probability: false`. Scores reflect taxonomy transition-graph affinity, **NOT** employment or promotion guarantees. Per-role AP analysis highlights low test support on `data_scientist` (`AP = 0.0435`).

### Verified Metrics (`data_origin="synthetic"`)
| Metric | Historical `v1` | `v2` Candidate-Disjoint | Job-Disjoint Track | Strict Cold-Start Track |
| :--- | :---: | :---: | :---: | :---: |
| Micro-F1 / Macro-F1 | 0.9608 / — | **0.9827 / 0.9172** | 0.9827 / 0.9172 | **0.9854 / 0.9079** |
| Mean AP | 0.9372 | **0.9288** | 0.9288 | **0.9298** |
| Recall@3 / Recall@5 | 0.8983 / 0.9865 | **0.8969 / 0.9958** | 0.8969 / 0.9958 | **0.8937 / 0.9964** |
| Top-5 Catalog Coverage | — | **0.9286** | 0.9286 | **0.9286** |

---

## Intended Use, Biases & Deployment Constraints
- **Intended Use (Current `experimental` Models):** Local engineering development, CI regression testing, and architectural benchmarking ONLY.
- **Prohibited Use:** Automated candidate screening, real hiring decisions, or representing synthetic benchmark metrics as production predictive quality.
- **Fairness Limitation:** Demographic bias, disparate impact, and subgroup calibration have **NOT** been evaluated because no real-world consented candidate dataset is available yet.
