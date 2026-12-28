# ML Data Integrity & Model Governance Remediation Report (F-03)

**Date:** 2026-12-28  
**Audit Finding Addressed:** **F-03 [P0]** — Severe ML Data Leakage, Tokenizer Leakage, Synthetic Label Circularity & Premature Production Promotion (`docs/INDEPENDENT_AUDIT_REPORT.md`).  
**Execution Environment:** Windows, Python `3.12.10`, PyTorch `2.16.0+cpu` (`CUDA=False`), Intel64 CPU, 14.98 GB free disk.

---

## 1. Executive Summary

### Original F-03 Root Causes
1. **92.5% Candidate Leakage (`222/240` test pairs):** `SyntheticTalentAdapter.load()` partitioned jobs by `job_id` while sampling candidates from the global 320-candidate pool across all splits (`162/173` unique test candidates also appeared in training). `validate_dataset_bundle()` only checked `job_id` leakage.
2. **Tokenizer Leakage (`train + val + test`):** `_prepare_matching_records()` built `all_texts` over every candidate and job before splitting, and `train_matching_model()` fitted `TalentTokenizer` on the entire corpus with zero provenance or checksum verification.
3. **Synthetic Models Misclassified as `production` + Stale `manifest.json`:** `configs/*.yaml` auto-promoted synthetic models (`promote_to_production: true`), `ModelRegistry.promote_to_production()` enforced zero provenance/origin gates, and it updated `registry_index.json` without updating `models_store/*/v1/manifest.json` (leaving all 4 `v1` manifests stuck at `"staging"` while `registry_index.json` claimed `"production"`).
4. **Synthetic Label Circularity:** Synthetic labels for Models A/B/C/D derive from deterministic rubric/taxonomy formulas reconstructable from input features, making high synthetic metrics invalid as evidence of real-world hiring performance.

### Implemented Remediation
- Built a strict entity-aware splitting and fail-closed leakage-gate framework ([ml/datasets/splits.py](file:///d:/talent-intelligence-platform/ml/datasets/splits.py)) supporting `candidate_disjoint`, `job_disjoint`, `strict_cold_start`, and `temporal` tracks with immutable `split_manifest.json` artifacts.
- Fixed `TalentTokenizer` ([ml/preprocessing/tokenizer.py](file:///d:/talent-intelligence-platform/ml/preprocessing/tokenizer.py)) and `train_matching_model()` ([ml/training/train.py](file:///d:/talent-intelligence-platform/ml/training/train.py)) to fit strictly on unique train-split texts only (`corpus_split="train_only"`), persisting `tokenizer_provenance.json` and verifying tokenizer SHA-256 on load in `InferenceEngine`.
- Added serializable train-only feature standardization (`TrainOnlyFeatureScaler` in [ml/preprocessing/scalers.py](file:///d:/talent-intelligence-platform/ml/preprocessing/scalers.py)) and standardized trusted `data_origin` metadata (`synthetic`, `public_licensed`, `consented_real_world`, `internal_annotated`).
- Implemented fail-closed production promotion governance in [ml/registry/store.py](file:///d:/talent-intelligence-platform/ml/registry/store.py) enforced identically across registry, API (`MLOpsService`), training, and export CLI while preserving all F-01 platform-admin checks.
- Reconciled all 4 historical `v1` synthetic artifacts (`production -> experimental`, synced `manifest.json`, preserved original weights/checksums/metrics untouched), retrained all 4 models into fresh immutable `v2` versions (`stage="experimental"`), independently recomputed all `v2` metrics from disk, and benchmarked `job_disjoint` and `strict_cold_start` tracks.
- Added comprehensive F-03 regression tests ([ml/tests/test_f03_data_integrity_and_governance.py](file:///d:/talent-intelligence-platform/ml/tests/test_f03_data_integrity_and_governance.py)), CI integrity gates (`.github/workflows/ci.yml`), and full governance documentation.

### Final F-03 Verdict
**`F-03 RESOLVED — DATA INTEGRITY AND GOVERNANCE VERIFIED.`**

### Remaining Limitations
- **Real-world predictive quality and fairness remain UNVALIDATED** because no licensed or consented real-world hiring dataset is currently onboarded; the production promotion gate therefore remains **intentionally closed** (0 models in `production`).
- **Overall platform remains NOT READY FOR PRODUCTION** due to out-of-scope audit blockers (F-04..F-12, including F-08 Model B training-serving skew).

---

## 2. Data Leakage Investigation

| Verification Check | Original `v1` (`synthetic_v1`) | New `v2` (`candidate_disjoint`) | New `job_disjoint` Track | New `strict_cold_start` Track |
|---|---:|---:|---:|---:|
| Candidate overlap (`train ∩ test`) | **162 / 173 (92.5% test pairs)** | **0** | 161 (permitted for unseen-job track) | **0** |
| Candidate overlap (`train ∩ val`) | **143 / 154 (92.8% val pairs)** | **0** | 157 (permitted for unseen-job track) | **0** |
| Candidate overlap (`val ∩ test`) | Non-zero | **0** | 88 (permitted for unseen-job track) | **0** |
| Job overlap (`train ∩ test`) | 0 | 84 (permitted for unseen-cand track) | **0** | **0** |
| Pair overlap (`train / val / test`) | 0 | **0** | **0** | **0** |
| Duplicate records (all 4 tables) | 0 | **0** | **0** | **0** |
| Career transitions candidate overlap | 0 (unaligned mod-20 split) | **0** (aligned with `pairs` manifest) | **0** | **0** |
| Discarded cross-block pairs | 0 | 0 | 0 | **782** (65/17.5/17.5; 683 at 70/15/15) |
| Temporal validation | Not implemented | `NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS` | `NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS` | `NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS` |

- **Automated Leakage Gates:** `assert_no_duplicate_samples()`, `assert_no_pair_overlap()`, `assert_no_candidate_overlap()`, `assert_no_job_overlap()`, `assert_valid_ranking_groups()`, and `assert_split_integrity()` now run automatically before training and evaluation, raising `DataLeakageError` (fail closed) on any violation.
- **Preprocessing Leakage Findings:** Audit confirmed numeric scaling in Models A/B/C/D uses static bounded transforms (`years / 20.0`, ordinal degree `/ 4.0`, static taxonomy multi-hot) with zero data-dependent fitting on val/test; `TrainOnlyFeatureScaler` (`ml/preprocessing/scalers.py`) was added with explicit `split_name="train"` guards and SHA-256 serialization for any future learned scalers.

---

## 3. Tokenizer Remediation

- **Original Behavior:** `_prepare_matching_records()` appended every candidate and job text across `train`, `val`, and `test` into `all_texts`, which `TalentTokenizer.train_from_texts()` consumed without split guards or provenance.
- **Updated Behavior:**
  - `_prepare_matching_records()` constructs `train_only_texts` strictly from unique `candidate_id`s and `job_id`s appearing in `splits["train"]`.
  - `TalentTokenizer.train_from_texts()` enforces `corpus_split == "train_only"` (raising `ValueError` for `"val"`, `"test"`, or `"all"`), verifies deterministic special token IDs (`[PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3`), and saves `tokenizer_provenance.json` with SHA-256 checksum.
  - `matching:v2` tokenizer provenance: `fitting_corpus_split="train_only"`, SHA-256 `489bd6e5c48db3b430156a0c738a427fbeddfa7415b81d56b517f69562498c21`, `val_unk_rate=0.0`, `test_unk_rate=9.1e-05` (`strict_cold_start` `test_unk_rate=0.000312`).
- **Verification:** `test_tokenizer_train_only_isolation_unk_handling_and_checksum` proves val/test-only words never enter the vocabulary, unseen tokens map to `[UNK]` (ID `1`), reload reproduces exact token IDs, and `InferenceEngine` refuses to load a tampered `tokenizer.json`.

---

## 4. Synthetic Data Audit

- **Generator Provenance:** `SyntheticTalentAdapter` (`ml/datasets/synthetic.py`), `data_origin="synthetic"`, `dataset_version="syn-s42-32f433896a"`, checksum `32f433896a1c3eeb797e57123cf0e4238db9b5491071442b01bc997162ee9c1a`.
- **Label Generation & Circularity Findings:**
  1. **Models A & B:** `rubric_score = 0.48*req_overlap + 0.14*transfer_ratio + 0.12*pref_overlap + 0.14*exp_score + 0.05*edu_ok + 0.07*role_match + N(0, 0.03)`. Model B receives those exact 6 deterministic terms directly in `features[2..7]`, explaining why both PyTorch and GBDT score `> 0.99` NDCG@5 even without entity overlap.
  2. **Model C:** `gap_target = (is_req | is_pref) & ~has_skill` is a deterministic boolean function of its own multi-hot inputs; `transfer_target` is derived directly from `data/taxonomy/talent_taxonomy.json` edges.
  3. **Model D:** `target_roles` is deterministically computed from `occ.next_roles` plus lateral roles with `>= 55%` core skill overlap.
- **Taxonomy Honesty:** `data/taxonomy/talent_taxonomy.json` uses locally authored ESCO/O*NET conceptual IDs (`ESCO-SK-PY`, `ONET-15-2051-ML`) and 134 manually curated transfer edges, explicitly distinguished in `docs/DATASETS.md` from official ESCO v1.1 / O*NET 28.x exports.
- **No Cosmetic Distortion:** The generator was preserved intact for historical reproducibility without injecting fake noise; instead, synthetic metrics are strictly segregated from real-world production claims.

---

## 5. Model-by-Model Results

All 4 `v2` models were trained fresh on `data/processed/synthetic_v2_candidate_disjoint` (`seed=42`, `split_strategy="candidate_disjoint"`, `stage="experimental"`), registered immutably without modifying historical `v1` checkpoints, and independently recomputed from disk (`artifact_verified: true`, 4-decimal exact match).

| Model | Old Version & Preserved SHA-256 | New Version & SHA-256 | Split & Config | Old `v1` Metric (Leaked) | New `v2` Candidate-Disjoint | New Job-Disjoint | Strict Cold-Start |
|---|---|---|---|---:|---:|---:|---:|
| **Model A: Matching** | `v1` (`431686e6...730f143`, demoted to `experimental`) | `v2` (`71822bcb...59ca4de0`, `experimental`, 8 epochs, 279.3s, MLflow `bf53152e...`) | `configs/matching.yaml`, `candidate_disjoint`, train-only tokenizer (`489bd6e5...`) | ROC-AUC `0.9788`, PR-AUC `0.9442`, F1 `0.9455`, Acc `0.9625`, Brier `0.0402`, ECE `0.0463`, Ret NDCG@5 `0.9415` | ROC-AUC **`0.9721`**, PR-AUC **`0.9328`**, Prec **`0.9054`**, Rec **`0.9306`**, F1 **`0.9178`**, Acc **`0.9403`**, Brier **`0.0530`**, ECE **`0.0426`**, Ret NDCG@5 **`0.7947`** | ROC-AUC `0.9907`, F1 `0.9784`, Brier `0.0276`, ECE `0.0682`, Ret NDCG@5 `0.9293` | ROC-AUC **`0.9316`**, PR-AUC **`0.9165`**, F1 **`0.8421`**, Acc **`0.8966`**, Brier **`0.0873`**, ECE **`0.1172`**, Ret NDCG@5 **`0.8647`** |
| **Model B: Ranking** | `v1` (`381b7d78...27ee74ec3`, demoted to `experimental`) | `v2` (`8b109331...90a5b998b`, `experimental`, 14 epochs, 2.91s, `mlflow_run_id: null` [F-09]) | `configs/ranking.yaml`, ListNet listwise, 44 evaluable test groups (21 `<2` cands, 19 `0` pos) | PyTorch NDCG@5 `0.9967` vs GBDT `0.9989` | PyTorch NDCG@5 **`0.9959`** (MAP `1.0000`) vs GBDT **`0.9964`** | PyTorch NDCG@5 `0.9942` vs GBDT `0.9787` | PyTorch NDCG@5 **`0.9919`** (MAP `0.9722`) vs GBDT **`0.9919`** (6 groups) |
| **Model C: Skill Gap** | `v1` (`a7f37b0d...3a0c4ce86`, demoted to `experimental`) | `v2` (`a4cd0752...57f805fb9b`, `experimental`, 28 epochs, 26.67s, `mlflow_run_id: null` [F-09]) | `configs/skill_gap.yaml`, `candidate_disjoint`, 64 skills | Micro-F1 `0.8264`, mAP `0.8925`, R@5 `0.6830`, Imp MAE `0.0509`, Tr MAE `0.0969` | Micro-F1 **`0.9468`**, Macro-F1 **`0.9309`**, mAP **`0.9729`**, R@5 **`0.7836`**, Imp MAE **`0.0300`**, Tr MAE **`0.1099`** | Micro-F1 `0.8372`, Macro-F1 `0.8260`, mAP `0.9134`, R@5 `0.7060` | Micro-F1 **`0.8253`**, Macro-F1 **`0.8225`**, mAP **`0.9373`**, R@5 **`0.6858`**, Tr MAE **`0.1308`** |
| **Model D: Career Path** | `v1` (`2ad79e2b...d8215a623`, demoted to `experimental`) | `v2` (`92f45e44...8d0a5a365`, `experimental`, 45 epochs, 9.71s, `mlflow_run_id: null` [F-09]) | `configs/career_path.yaml`, `candidate_disjoint` (224/48/48), `is_hiring_probability=False` | Micro-F1 `0.9608`, mAP `0.9372`, R@3 `0.8983`, R@5 `0.9865` | Micro-F1 **`0.9827`**, Macro-F1 **`0.9172`**, mAP **`0.9288`**, R@3 **`0.8969`**, R@5 **`0.9958`**, Top-5 Cov **`0.9286`** | Micro-F1 `0.9827`, Macro-F1 `0.9172`, mAP `0.9288` | Micro-F1 **`0.9854`**, Macro-F1 **`0.9079`**, mAP **`0.9298`**, R@3 **`0.8937`**, R@5 **`0.9964`** |

**Model B F-08 Assessment:** Because **F-08** (training on multi-hot skill cosine proxy vs. serving Model A similarity/confidence) remains unresolved, `ranking:v2` is explicitly tagged `governance.feature_contract_compatible = False`. Its ranking evaluation is valid for **offline synthetic benchmarking ONLY** — it is **NOT** valid for online production serving until F-08 is resolved.

---

## 6. Model Registry Governance

- **Reconciliation Evidence (`models_store/governance_reconciliation.json`):**
  - All 4 historical `v1` models (`matching`, `ranking`, `skill_gap`, `career_path`) had `index_stage_before="production"` and `manifest_stage_before="staging"`.
  - All 4 were reconciled to `stage="experimental"` across **both** `registry_index.json` and `<model>/v1/manifest.json` with `checkpoint_integrity_ok=true` (zero checkpoint or historical metric modifications).
- **Fail-Closed Production Gate (`ml/registry/store.py`):**
  - Enforced across `ModelRegistry.register_model(stage="production")`, `ModelRegistry.promote_to_production()`, `ModelRegistry.transition_stage()`, `MLOpsService.promote_model()`, `ml/training/train.py`, and `ml/training/export.py --promote`.
  - Blocks `production` on: `data_origin == "synthetic"`, missing/unknown `data_origin`, `governance.real_data_verified != True`, `leakage_checks_passed != True`, missing `split_manifest_sha256`, `manifest.json` vs `registry_index.json` mismatch, corrupted checkpoint or tokenizer SHA-256, incomplete governance flags, or missing `approver_id`.
  - **F-01 Preserved:** `MLOpsService.promote_model()` continues enforcing live DB `User.is_platform_admin` (`403` for non-platform admins) AND now additionally fails closed with `422` if a platform admin attempts to promote a synthetic model.
- **Secondary Training Manifest (`training_manifest.json`):** Written alongside every `v2` artifact (`models_store/*/v2/training_manifest.json`) capturing Python/PyTorch versions, git commit, dataset/split/tokenizer hashes, duration, and explicit `mlflow_tracking_status` (`logged` for `matching:v2`, `unavailable_or_failed` for Models B/C/D due to out-of-scope F-09).

---

## 7. Test Results

| Command | Executed | Passed | Failed | Skipped | Notes |
|---|---|---:|---:|---:|---|
| `ruff check backend ml scripts` | All Python files | All | 0 | 0 | `All checks passed!` |
| `mypy backend/app ml` | 76 source files | 76 | 0 | 0 | `Success: no issues found in 76 source files` |
| `$env:CELERY_TASK_ALWAYS_EAGER='true'; pytest ml/tests backend/tests -v` | 33 tests | **32** | **0** | **1** | 19.70s; only skip is `ml/tests/test_models.py:149` (local CPU-only PyTorch wheel) |
| `python scripts/reconcile_and_benchmark_f03.py` | 4 v1 reconciliations + 12 PyTorch trainings (3 tracks × 4 models) + 4 independent checkpoint recomputations | All | 0 | 0 | 572.7s; exact 4-decimal recomputation match; output in `artifacts/f03_evaluation_comparison.json` |
| `python -m ml.training.evaluate --model-name matching --model-version v2` | Checkpoint + tokenizer SHA-256 + split leakage + recomputation | Pass | 0 | 0 | Verified `artifact_verified: true`, `roc_auc: 0.9721` |

**Regression Suites Verified:**
- `ml/tests/test_f03_data_integrity_and_governance.py` (6/6 passed — split isolation, fail-closed leakage gates, train-only tokenizer & UNK & checksum tamper detection, train-only scaler, all fail-closed registry promotion gates, end-to-end training & inference verification)
- `ml/tests/test_pipeline_and_metrics.py` (6/6 passed)
- `ml/tests/test_models.py` (8 passed, 1 CUDA skipped)
- `ml/tests/test_training_and_inference.py` (1/1 passed — strengthened to verify synthetic promotion rejection)
- `backend/tests/test_f01_global_model_promotion.py` (1/1 passed — F-01 platform auth + F-03 synthetic rejection)
- `backend/tests/test_f02_rbac_invitations_ownership.py` (3/3 passed)
- `backend/tests/test_auth_and_rbac.py` (3/3 passed)
- `backend/tests/test_talent_ml_concurrency_idempotency.py` (2/2 passed, incl. Alembic upgrade/downgrade)
- `backend/tests/test_tenant_isolation_and_security.py` (2/2 passed)

---

## 8. Remaining Risks

1. **Real-World Evaluation & Fairness NOT Completed:** All 4 `v2` models remain synthetic-only (`experimental`). Real-world recruiting accuracy, linguistic robustness, temporal drift, and subgroup fairness are completely unvalidated.
2. **F-08 [P1] Model B Training-Serving Feature Skew (Out of Scope):** `ranking:v2` trains on skill cosine proxies while online inference feeds Model A embeddings/confidence (`governance.feature_contract_compatible = False`).
3. **F-09 [P1] MLflow Sequential Windows URI Failure (Out of Scope):** `mlflow_run_id` was recorded for `matching:v2` (`bf53152e16114ed892b8d59031537ace`) and failed silently (`null`) for `ranking:v2`, `skill_gap:v2`, `career_path:v2`; `training_manifest.json` explicitly flags `"mlflow_tracking_status": "unavailable_or_failed"` so provenance is preserved and never overstated.
4. **Other Open Audit Blockers (Out of Scope):** F-04 (Dockerfiles/Compose healthchecks), F-05 (PostgreSQL concurrency & frozen initial migration), F-06 (Redis outage hang & Celery retry idempotency), F-07 (frontend refresh stampede), F-10 (remote inference & `:8001` auth), F-11 (ClamAV/DOCX ZIP-bomb/PDF/PII anonymization), F-12 (`CrossAttentionMatcher` gradients/serving), F-14 (distributed rate limiting).
5. **Hardware Limitation:** Verified on CPU only (`torch 2.16.0+cpu`); CUDA training/AMP/VRAM bounds on GTX 1650 (4 GB) remain unverified.

---

## 9. Final Verdict

**`F-03 RESOLVED — DATA INTEGRITY AND GOVERNANCE VERIFIED.`**

*(Overall platform status remains **NOT READY FOR PRODUCTION** pending resolution of real-world dataset validation and open P1 blockers F-04..F-12.)*

---

## 10. Next Required Actions

1. **Resolve F-08 (Model B Training-Serving Feature Alignment):** Generate out-of-fold Model A similarity/confidence predictions strictly on `train` (and held-out predictions on `val`/`test`) and retrain Model B (`ranking:v3`), verifying `sim_mae == 0` between offline evaluation and `InferenceEngine.rank_candidates()`.
2. **Resolve F-09 (MLflow Windows File URI Handling):** Replace `Path(uri.removeprefix("file:"))` in `ml/training/utils.py` with `urllib.parse.urlparse` + `url2pathname` and log explicit warnings on failure; verify all 4 models capture non-null `mlflow_run_id` in sequential runs.
3. **Resolve Infrastructure & Security P1 Blockers (F-04..F-07, F-10..F-12, F-14):** Fix Dockerfiles/Compose, verify PostgreSQL 16 concurrency & Redis/Celery failover, secure standalone inference `:8001`, harden DOCX/PDF/AV/PII pipelines, and fix frontend refresh deduplication.
4. **Onboard Licensed / Consented Real-World Data & Fairness Audit:** Ingest authentic labeled candidate-job interactions via `PublicCSVDatasetAdapter` with real timestamps, run `candidate_disjoint`, `strict_cold_start`, and `temporal` evaluations, complete subgroup fairness review, and only then seek platform-admin approval to transition validated models to `staging` and `production`.
