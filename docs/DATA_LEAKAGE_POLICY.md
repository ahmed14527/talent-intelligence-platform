# Data Leakage Prevention Policy

**Effective:** 2026-12-28 (F-03 Remediation)  
**Enforcement:** Automated fail-closed gates in `ml/datasets/splits.py`, `ml/datasets/validation.py`, `ml/preprocessing/tokenizer.py`, `ml/preprocessing/scalers.py`, and GitHub Actions CI (`.github/workflows/ci.yml`).

---

## 1. Mandatory Entity-Isolation Invariants

Every training and evaluation run MUST declare an explicit `split_strategy` and pass `assert_split_integrity()` before fitting any tokenizer, feature scaler, or model weights. Violations raise `DataLeakageError` and abort execution (fail closed).

| Split Strategy | Required Isolation Invariant | Permitted Overlap | Evaluation Objective |
|---|---|---|---|
| `candidate_disjoint` | `cand(train) ∩ cand(val) = ∅`, `cand(train) ∩ cand(test) = ∅`, `cand(val) ∩ cand(test) = ∅`; aligned across `pairs` and `career_transitions` | `job_id` may overlap | Generalization to **unseen candidates** against existing jobs |
| `job_disjoint` | `job(train) ∩ job(val) = ∅`, `job(train) ∩ job(test) = ∅`, `job(val) ∩ job(test) = ∅`; `career_transitions` remains candidate-disjoint | `candidate_id` may overlap in `pairs` | Generalization to **unseen jobs** |
| `strict_cold_start` | Zero `candidate_id` overlap **AND** zero `job_id` overlap across `train`, `val`, `test`; cross-block pairs excluded and logged | None | Simultaneous **unseen-candidate + unseen-job** cold-start generalization |
| `temporal` | Chronological monotonicity (`max(train_ts) <= min(val_ts)` and `max(val_ts) <= min(test_ts)`) using authentic timestamps | None across time cutoffs | Forward-in-time production drift evaluation (**NOT AVAILABLE** for synthetic data without authentic timestamps) |

### Universal Invariants (All Strategies)
1. **Zero Duplicate Primary Keys:** No duplicate `candidate_id`, `job_id`, `(candidate_id, job_id)` pair, or `career_transitions.candidate_id`.
2. **Zero Pair Overlap:** No `(candidate_id, job_id)` pair may appear in more than one partition.
3. **Referential Integrity:** Every pair must reference valid entities in `candidates` and `jobs`.
4. **Transparent Ranking Query Audit:** Every ranking split logs total job groups, evaluable job groups (`>= 2` candidates AND `>= 1` positive), and excluded groups with explicit exclusion counts (`excluded_too_small`, `excluded_no_positive`).

---

## 2. Train-Only Tokenizer & Preprocessing Rule

1. **Tokenizer Fitting (`ml/preprocessing/tokenizer.py`):**
   - `TalentTokenizer.train_from_texts()` requires `corpus_split="train_only"` and rejects any other value.
   - Training corpora are assembled strictly from unique `candidate_id`s and `job_id`s appearing in `splits["train"]`.
   - Validation and test texts are encoded using the frozen training vocabulary; unseen subwords map to `[UNK]` (ID `1`).
   - Every saved `tokenizer.json` persists companion `tokenizer_provenance.json` (fitting corpus split, dataset version, split fingerprint, SHA-256 checksum). `InferenceEngine` verifies the tokenizer checksum on load.
2. **Learned Feature Transformations (`ml/preprocessing/scalers.py`):**
   - `TrainOnlyFeatureScaler.fit()` requires `split_name="train"` and rejects validation or test fitting.
   - Static bounded normalizations (`years / 20.0`, ordinal degree rank `/ 4.0`) and static external taxonomy mappings (`data/taxonomy/talent_taxonomy.json`) are explicitly documented in `training_manifest.json` as non-data-fitted transforms.
3. **Calibration & Threshold Isolation:**
   - Model A's `PlattCalibrationHead` is fitted strictly on held-out `val` similarities (`model.calibration.fit_validation(...)`).
   - The `test` split is NEVER used for early stopping, checkpoint selection, calibration fitting, or hyperparameter tuning.

---

## 3. Split Manifest & CI Enforcement

- Every split produces an immutable `split_manifest.json` storing dataset ID/version, data origin, seed, strategy, entity counts, pair counts, discarded cross-block pair counts, overlap counts, duplicate counts, ranking group audit, SHA-256 ID fingerprints, temporal validation status, creation timestamp, and git commit.
- CI executes `pytest ml/tests/test_f03_data_integrity_and_governance.py ml/tests/test_pipeline_and_metrics.py -v` on every push and pull request; any leakage regression fails the build.
