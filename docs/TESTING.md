# Testing Strategy & Verification Results

## 1. Test Pyramid Coverage (Current Verified Counts)
- **Python ML + Backend Suite (`pytest ml/tests backend/tests -v`):** **39 passed, 0 failed, 1 skipped** (`test_models.py:149` skipped locally because local `.venv` uses CPU PyTorch wheel).
- **Frontend Suite (`npm run lint && npm test && npm run build`):** **2 test files, 9/9 passed**, strict `tsc --noEmit` passed, Vite production bundle built (`677.98 kB`).
- **Static Analysis:** `ruff check backend ml scripts` (**0 errors**), `mypy backend/app ml` (**0 errors across 82 source files**).
- **Live External Infrastructure Verification:**
  - **PostgreSQL 16 (`postgres:16-alpine`) + Redis 7 (`redis:7-alpine`)**: `scripts/verify_postgres_redis_integration.py` (**7/7 integration checks passed**, saved in `artifacts/pg16_redis7_integration_results.json`).
  - **Two-Process Live Remote Inference (`ml.inference.server:app` + `backend.app.main:app`)**: `scripts/verify_remote_inference_live_bench.py` (**all 4 remote models + 401 auth check + 75/75 benchmark requests passed**, saved in `artifacts/live_remote_inference_benchmark.json`).

### Machine Learning Suite (`ml/tests/`)
- `ml/tests/test_models.py`: Tensor shapes, L2 normalization, finite gradients, Platt calibration monotonicity, pointwise/pairwise/listwise ranking losses, conditional CUDA test.
- `ml/tests/test_pipeline_and_metrics.py`: Deterministic dataset reproducibility, Pandera validation, prompt-injection-safe resume parsing, ESCO/O*NET transferability guard, ranking/classification metrics, PSI/KS/centroid drift detection.
- `ml/tests/test_training_and_inference.py`: End-to-end training smoke test, checkpoint recovery (`--resume`), registry immutability, SHA-256 tamper detection, `InferenceEngine` tests.
- `ml/tests/test_f03_data_integrity_and_governance.py` **(F-03 Preserved)**: Candidate-disjoint / job-disjoint / cold-start leakage gates, train-only tokenizer isolation, synthetic production promotion blocking, split & manifest integrity.
- `ml/tests/test_hardening_f08_f09_f12.py` **(F-08 / F-09 / F-12)**:
  - Model B `ranking_feature_contract:v2` schema validation, OOF training -> online serving exact numerical parity (`sim_mae=0.0`, `conf_mae=0.0`), independent evaluation recomputation.
  - MLflow Windows file URI normalization (`urllib.parse` + `url2pathname`), 4 sequential non-null MLflow runs across 4 experiments, visible failure reporting on unreachable HTTP URI.
  - `CrossAttentionMatcher` 14/14 non-zero parameter gradients + active Stage-2 reranking in `InferenceEngine`.

### Backend API, Security & Reliability Suite (`backend/tests/`)
- `backend/tests/test_auth_and_rbac.py`: Registration, Argon2id login, refresh token rotation, reuse detection & family revocation, RBAC, security headers, PII log redaction.
- `backend/tests/test_f01_global_model_promotion.py` **(F-01 Preserved)**: Platform admin authorization matrix for global model promotion (denies tenant admin/owner/ML_MANAGE; allows platform admin; audits denials).
- `backend/tests/test_f02_rbac_invitations_ownership.py` **(F-02 Preserved)**: Role hierarchy enforcement, consent-based hashed invitations preventing cross-tenant co-option/enumeration, atomic ownership transfer.
- `backend/tests/test_tenant_isolation_and_security.py`: Cross-tenant isolation (`404`), upload validation, privacy anonymization.
- `backend/tests/test_talent_ml_concurrency_idempotency.py`: CRUD, optimistic concurrency (`409`), idempotency (`409` on payload mismatch), sync/async matching, Alembic `upgrade head -> downgrade base -> upgrade head`.
- `backend/tests/test_hardening_f05_f06_f10_f11_f14.py` **(F-05 / F-06 / F-10 / F-11 / F-14)**:
  - Celery task redelivery idempotency (zero duplicate `MatchingResult` rows) and fast-fail `503` on Redis broker outage (<5 s).
  - Remote inference service-JWT auth matrix (missing, malformed, expired, wrong audience, wrong scope -> `401`/`403`; authenticated `RemoteInferenceClient` routing; no silent fallback on unreachable server).
  - Native TCP `ClamAVScanner` (`zINSTREAM\0`) against live local mock TCP `clamd` (clean/infected/unreachable fail-closed `503`), DOCX ZIP-bomb/traversal/XXE defense, `pypdf` compressed PDF parsing, full child-table + explanation JSON PII anonymization, bare JWT log redaction.
  - Trusted-proxy CIDR IP resolution, bounded LRU memory fallback, Redis fail-closed `503` on sensitive routes.

### Frontend Suite (`frontend/src/__tests__/`)
- `frontend/src/__tests__/App.test.tsx`: Component tests (`ErrorAlert`, `EmptyState`, Auth flow).
- `frontend/src/__tests__/authRefresh.test.ts` **(F-07)**: 10 concurrent 401s -> single refresh call, at-most-once retry, failed refresh single expiry, logout-during-refresh race guard, non-refreshable auth-path skip, Web Locks cross-tab token reuse.

## 2. Reproducible Commands
```bash
# Python ML + Backend tests
pytest ml/tests backend/tests -v

# Linting & Static Type Checking
ruff check backend ml scripts
mypy backend/app ml

# Frontend typecheck, unit tests, and production build
cd frontend && npm run lint && npm test && npm run build

# Live two-process remote inference verification & latency benchmark
python scripts/verify_remote_inference_live_bench.py

# Live PostgreSQL 16 + Redis 7 concurrency & distributed rate-limit integration
python scripts/verify_postgres_redis_integration.py
```
