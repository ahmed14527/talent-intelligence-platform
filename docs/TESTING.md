# Testing Strategy & Verification Results

## 1. Test Pyramid Coverage

### Machine Learning Suite (`ml/tests/`)
- `ml/tests/test_models.py`:
  - Tensor shape checks across all 4 PyTorch models (Model A with & without cross-attention, Model B, Model C, Model D)
  - L2 embedding normalization invariants
  - Finite non-zero gradient flow across trainable parameters
  - Platt calibration monotonicity on held-out validation similarities
  - All 3 Learning-to-Rank losses (`pointwise`, `pairwise`, `listwise`)
  - Conditional CUDA GPU compatibility test (`@pytest.mark.skipif(not torch.cuda.is_available(), ...)`)
- `ml/tests/test_pipeline_and_metrics.py`:
  - Deterministic synthetic dataset reproducibility & Pandera schema validation
  - Explicit **job-split data leakage detection** gate
  - Prompt-injection-safe resume parsing (skills, experience, education, directive filtering)
  - ESCO/O*NET taxonomy transferability guard (verifying unsupported skill edges are never invented)
  - Exactness tests for NDCG@5/10, MRR, MAP, Precision@K, Recall@K, ROC-AUC, ECE
  - Statistical & embedding drift detection (`healthy` vs `critical` PSI & cosine centroid shift)
- `ml/tests/test_training_and_inference.py`:
  - End-to-end training smoke test for all 4 PyTorch models
  - Checkpoint recovery (`--resume`) from saved checkpoint into version `v2`
  - Model Registry immutability guard (blocks overwriting `production` models)
  - SHA-256 tamper detection test (corrupting checkpoint fails verification)
  - Full `InferenceEngine` test across matching, caching, ranking, skill gaps, and career path recommendations

### Backend API, Security & Database Suite (`backend/tests/`)
- `backend/tests/test_auth_and_rbac.py`:
  - Registration, Argon2id login, JWT access tokens, refresh token rotation
  - **Refresh token reuse detection** (replaying a rotated token revokes the entire token family)
  - Logout revocation
  - RBAC enforcement across `owner` vs `viewer` roles (`200` vs `403`)
  - HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `X-Request-ID`)
  - Structured JSON log PII redaction (emails, phone numbers, bearer tokens, sensitive keys)
- `backend/tests/test_tenant_isolation_and_security.py`:
  - Strict cross-tenant isolation (`404` on cross-tenant GET/PATCH/DELETE/matching/ranking)
  - Secure resume upload validation (rejects `.exe`, spoofed `.pdf` magic bytes, EICAR malware test signature; accepts & sanitizes prompt-injection payloads)
  - Privacy anonymization workflow stripping candidate PII
- `backend/tests/test_talent_ml_concurrency_idempotency.py`:
  - Candidate & Job CRUD + taxonomy normalization
  - **Optimistic concurrency control** (`expected_version` mismatch returns `409 Conflict`)
  - **Idempotency-Key** replay returns identical result; mismatched payload returns `409 Conflict`
  - Sync & async Celery batch matching with observable `MatchingRequest.status`
  - Ranking, Skill Gap, Career Path, MLOps, Health, Readiness, and Prometheus `/metrics`
  - **Alembic migration round-trip test** (`upgrade head` → `downgrade base` → `upgrade head`)

### Frontend Suite (`frontend/src/__tests__/`)
- Component tests (`ErrorAlert`, `EmptyState`)
- Authentication flow tests (Sign In / Register Org toggle, API submission, token persistence)
- Strict TypeScript compilation (`tsc --noEmit`) & Vite production bundle (`npm run build`)

## 2. Reproducible Commands
```bash
# Python ML + Backend tests
pytest ml/tests backend/tests -v

# Linting & Static Type Checking
ruff check backend ml scripts
mypy backend/app ml

# Frontend typecheck, unit tests, and production build
cd frontend && npm run lint && npm test && npm run build
```
