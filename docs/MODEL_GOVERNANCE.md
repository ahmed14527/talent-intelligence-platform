# Model Governance & Lifecycle Policy

**Effective:** 2026-12-28 (F-01 + F-03 Remediation)  
**Enforcement Points:** `ml/registry/store.py` (`ModelRegistry`), `backend/app/services/mlops_service.py` (`MLOpsService`), `ml/training/train.py`, `ml/training/export.py`, `ml/inference/engine.py`.

---

## 1. Explicit Model Lifecycle

```text
Experimental
     |
     v
 Validated
     |
     v
  Staging
     |
     v
 Production
     |
     v
  Archived
```

| Stage | Permitted Data Origins | Permitted Use | Transition Requirement |
|---|---|---|---|
| `experimental` | `synthetic`, `public_licensed`, `consented_real_world`, `internal_annotated` | Local development, CI smoke tests, architecture benchmarking, synthetic ablation | Default registration stage for synthetic & initial experiments |
| `validated` | `public_licensed`, `consented_real_world`, `internal_annotated` | Offline benchmark review, shadow testing | Leakage gates passed + reproducible evaluation metrics + checksum verified |
| `staging` | `public_licensed`, `consented_real_world`, `internal_annotated` | Pre-production integration & load validation | Passed feature-contract compatibility check + fairness review |
| `production` | **Trusted real-world origins ONLY** (`public_licensed`, `consented_real_world`, `internal_annotated`) | Live tenant-facing decision support (human-in-the-loop) | **Fail-closed production gate** (all 10 conditions below) + **Platform Admin (F-01)** |
| `archived` | Any previously promoted or retired model | Historical auditability & rollback reference | Automatically applied to prior `production` model on superseding promotion |

---

## 2. Fail-Closed Production Promotion Gate

`ModelRegistry.validate_production_eligibility()` blocks `production` registration or promotion (raising `RegistryError`) unless **every** condition is satisfied from trusted server-side metadata:

1. **Trusted Non-Synthetic Data Origin:** `data_origin` must be present, MUST NOT be `"synthetic"`, and must belong to `TRUSTED_REAL_DATA_ORIGINS`.
2. **Trusted Evaluation Verification:** `governance.real_data_verified == True` (cannot be satisfied by raw client payload strings).
3. **Automated Leakage Verification:** `leakage_checks_passed == True`, `governance.leakage_verified == True`, and non-empty `split_strategy` + `split_manifest_sha256`.
4. **Dataset Lineage:** Non-empty `dataset_version` provenance.
5. **Held-Out Evaluation Metrics:** Non-empty `metrics["test"]` and `governance.evaluation_verified == True`.
6. **Training-Serving Feature Contract Compatibility:** `governance.feature_contract_compatible == True` (Model B is explicitly marked `False` while Audit F-08 training-serving skew remains unresolved).
7. **Fairness & Bias Review:** `governance.fairness_reviewed == True`.
8. **Model Documentation:** `governance.documentation_complete == True`.
9. **Registry/Manifest Synchronization & Checksums:** On-disk `manifest.json` must exist and match `registry_index.json` on `model_name`, `version`, `stage`, `artifact_checksum_sha256`, `dataset_version`, and `data_origin`; checkpoint SHA-256 and tokenizer SHA-256 (when present) must match disk bytes.
10. **Platform-Level Approver (F-01):** Non-empty `approver_id` verified via live DB `User.is_platform_admin == True` (`PlatformPermission.PLATFORM_MODEL_PROMOTE`) at the API and service boundaries.

---

## 3. Immutable Artifacts & Synchronized Metadata

- **No Silent Overwrites:** Existing immutable versions (and all `production` versions) cannot be silently overwritten.
- **Synchronized Writes:** Every `register_model`, `transition_stage`, `promote_to_production`, and `reconcile_governance` operation atomically updates **both** `models_store/registry_index.json` and `models_store/<model>/<version>/manifest.json` and appends an immutable `lifecycle_history` entry.
- **Closed Gate When Real Data Is Absent:** Because no consented or licensed real-world recruiting outcome dataset is currently onboarded, **zero models are eligible for `production`**. The production gate remains intentionally closed until real-world training, independent evaluation, and fairness auditing are completed.
