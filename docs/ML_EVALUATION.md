# ML Evaluation Methodology & Multi-Track Benchmark Report

**Evaluation Code Revision:** `5ee7110` (F-03 Remediation)  
**Metric Implementation Version:** `2.0` (`ml/evaluation/metrics.py`, `ml/training/evaluate.py`)  
**Dataset:** `syn-s42-32f433896a` (`data_origin="synthetic"`, 320 candidates, 90 jobs, 1,440 pairs, 320 career transitions)  
**Execution Hardware:** CPU (`Intel64 Family 6 Model 154 Stepping 3`, Python 3.12.10, PyTorch `2.16.0+cpu`, `CUDA=False`)

---

## 1. Generalization Tracks & Split Verification

All evaluation tracks passed `assert_split_integrity()` (fail-closed leakage gates) prior to tokenizer fitting, model training, and evaluation:

| Track | Train / Val / Test Pairs | Candidate Overlap (`tr∩va / tr∩te / va∩te`) | Job Overlap (`tr∩va / tr∩te / va∩te`) | Pair Overlap | Discarded Cross-Block Pairs | Evaluable Test Ranking Groups |
|---|---:|---:|---:|---:|---:|---|
| **Historical `v1` (Leaked)** | 992 / 208 / 240 | 143 / **162** (92.5% pairs) / — | 0 / 0 / 0 | 0 | 0 | 15 / 15 |
| **`v2` Candidate-Disjoint** | 999 / 240 / 201 | **0 / 0 / 0** | 89 / 84 / 83 (permitted) | **0** | 0 | **44** / 84 (21 `<2` cands, 19 `0` pos) |
| **Job-Disjoint Track** | 1,008 / 224 / 208 | 157 / 161 / 88 (permitted) | **0 / 0 / 0** | **0** | 0 | **13** / 13 (0 excluded) |
| **Strict Cold-Start Track** | 600 / 29 / 29 (65/17.5/17.5) | **0 / 0 / 0** | **0 / 0 / 0** | **0** | 782 (683 at 70/15/15) | **6** / 13 (4 `<2` cands, 3 `0` pos — *low statistical power*) |
| **Temporal Validation** | `NOT AVAILABLE` | — | — | — | — | Synthetic dataset has no authentic timestamps |

*Note on Strict Cold-Start Sparsity:* Enforcing simultaneous candidate-disjoint and job-disjoint partitioning on a 320×90 sparse interaction graph removes cross-block pairs, leaving only 29 test pairs and 6 evaluable test ranking groups (mean group size `2.23`). These metrics are reported transparently with their low-sample-size caveat rather than weakening isolation constraints.

---

## 2. Old vs. New Multi-Track Comparison Table (100% Freshly Computed)

| Model & Primary Metric | Old Synthetic `v1` (Leaked) | New `v2` Candidate-Disjoint | New Job-Disjoint | Strict Cold-Start |
|---|---:|---:|---:|---:|
| **Model A (Matching)** — ROC-AUC | 0.9788 | **0.9721** | 0.9907 | **0.9316** |
| **Model A (Matching)** — PR-AUC | 0.9442 | **0.9328** | 0.9653 | **0.9165** |
| **Model A (Matching)** — F1 | 0.9455 | **0.9178** | 0.9784 | **0.8421** |
| **Model A (Matching)** — Accuracy | 0.9625 | **0.9403** | 0.9856 | **0.8966** |
| **Model A (Matching)** — Brier / ECE | 0.0402 / 0.0463 | **0.0530 / 0.0426** | 0.0276 / 0.0682 | **0.0873 / 0.1172** |
| **Model A (Matching)** — Retrieval NDCG@5 | 0.9415 | **0.7947** | 0.9293 | **0.8647** |
| **Model B (Ranking)** — PyTorch NDCG@5 | 0.9967 | **0.9959** | 0.9942 | **0.9919** |
| **Model B (Ranking)** — Classical GBDT NDCG@5 | 0.9989 | **0.9964** | 0.9787 | **0.9919** |
| **Model B (Ranking)** — PyTorch MAP | 1.0000 | **1.0000** | 1.0000 | **0.9722** |
| **Model C (Skill Gap)** — Micro-F1 / Macro-F1 | 0.8264 / `NOT EVALUATED` | **0.9468 / 0.9309** | 0.8372 / 0.8260 | **0.8253 / 0.8225** |
| **Model C (Skill Gap)** — Mean AP | 0.8925 | **0.9729** | 0.9134 | **0.9373** |
| **Model C (Skill Gap)** — Recall@5 | 0.6830 | **0.7836** | 0.7060 | **0.6858** |
| **Model C (Skill Gap)** — Imp / Transfer MAE | 0.0509 / 0.0969 | **0.0300 / 0.1099** | 0.0505 / 0.1038 | **0.0477 / 0.1308** |
| **Model D (Career Path)** — Micro-F1 / Macro-F1 | 0.9608 / `NOT EVALUATED` | **0.9827 / 0.9172** | 0.9827 / 0.9172 | **0.9854 / 0.9079** |
| **Model D (Career Path)** — Mean AP | 0.9372 | **0.9288** | 0.9288 | **0.9298** |
| **Model D (Career Path)** — Recall@3 / Recall@5 | 0.8983 / 0.9865 | **0.8969 / 0.9958** | 0.8969 / 0.9958 | **0.8937 / 0.9964** |

---

## 3. Why Metrics Shift When Leakage Is Removed

1. **Model A (Matching):** Eliminating 92.5% candidate overlap and restricting `TalentTokenizer` to training texts only reduced test ROC-AUC from `0.9788 -> 0.9721`, F1 from `0.9455 -> 0.9178`, and Retrieval NDCG@5 from `0.9415 -> 0.7947`. Under strict two-sided cold start (`strict_cold_start`), ROC-AUC dropped further to `0.9316`, F1 to `0.8421`, Brier score worsened from `0.0402 -> 0.0873`, and ECE rose from `0.0463 -> 0.1172`. This confirms that previously leaked metrics significantly overstated cold-start generalization and calibration stability.
2. **Model B (Ranking):** Remains `> 0.99` NDCG@5 across all tracks for both PyTorch and GBDT because features `[2..7]` are exact components of the synthetic rubric formula (`synthetic.py:213-221`). Furthermore, **F-08** (training on skill cosine proxy vs. serving Model A similarity/confidence) remains unresolved, so Model B is **valid for offline synthetic ablation only** — NOT online production serving.
3. **Model C (Skill Gap):** Achieves higher Micro-F1 on `candidate_disjoint` (`0.9468`) because the same 90 job skill vectors recur across splits, whereas unseen jobs in `job_disjoint` (`0.8372`) and `strict_cold_start` (`0.8253`, Transfer MAE `0.1308`) reveal the true generalization gap when facing unseen job requirements.
4. **Model D (Career Path):** Because `career_transitions` depends only on candidate profiles, candidate-disjoint evaluation yields identical metrics across the candidate-disjoint and job-disjoint tracks (`Micro-F1=0.9827`, `mAP=0.9288`). Per-role AP exposes severe class-support weakness on `data_scientist` (`AP=0.0435`).

---

## 4. Independent Checkpoint Recomputation

Every `v2` model was independently reloaded from disk (`python -m ml.training.evaluate --model-name <name> --model-version v2`) with SHA-256 checkpoint verification, SHA-256 tokenizer verification, manifest consistency verification, and fail-closed split integrity checking. All 4 models reproduced their recorded test metrics to **4 decimal places** (`artifact_verified: true`). Full raw JSON evidence is stored in `artifacts/f03_evaluation_comparison.json`.
