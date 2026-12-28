# Production Hardening Remediation Report (F-04 through F-12 and F-14)

**Platform:** Talent Intelligence Platform  
**Date:** 2026-12-28  
**Base Commit:** `3b15561` (preserving committed F-01, F-02, and F-03 remediations)  
**Working Tree State:** Uncommitted, reviewable hardening changes + verified artifacts  

---

## 1. Executive Summary

This report documents the root-cause remediation and independent verification of all remaining confirmed engineering, security, reliability, database, infrastructure, and ML serving findings (**F-04 through F-12 and F-14**) identified in the independent production-readiness audit.

All previously committed P0 remediations (**F-01** global model promotion platform auth, **F-02** RBAC hierarchy / consent invitations / atomic ownership transfer, and **F-03** candidate-disjoint splitting, train-only tokenizer fitting, and fail-closed synthetic model governance) were strictly preserved and re-verified with zero regressions.

### Key Verified Outcomes
- **Automated Test & Static Quality Gates:** `39 passed, 0 failed, 1 skipped` (CUDA skipped on local CPU wheel) across `ml/tests` and `backend/tests`; `9/9` frontend Vitest tests + `tsc --noEmit` + Vite production build (`677.98 kB`); `ruff check backend ml scripts` (`0` errors); `mypy backend/app ml` (`0` errors across `82` source files).
- **Live External Infrastructure Verification:** Real **PostgreSQL 16 (`postgres:16-alpine`)** multi-connection concurrency races + Alembic round-trip migrations and real **Redis 7 (`redis:7-alpine`)** Kombu broker transport + 2-replica distributed sliding-window rate limiting all passed (`artifacts/pg16_redis7_integration_results.json`).
- **Live Two-Process Remote Inference Verification:** Real two-process TCP/HTTP `backend.app.main:app` → `ml.inference.server:app` (`INFERENCE_MODE=remote`) verified across all four models (`matching:v2`, newly retrained `ranking:v3`, `skill_gap:v2`, `career_path:v2`) with HS256 service-JWT auth, `401` unauthenticated rejection, and `75/75` zero-error benchmark requests (`artifacts/live_remote_inference_benchmark.json`).
- **Honest Local Host Limitations:** `Dockerfile.backend` and `Dockerfile.frontend` built cleanly and all Compose overlays (`dev`, `prod`, `gpu`) validated via `docker compose config --quiet`, but full multi-container `docker compose up`, `Dockerfile.gpu` CUDA container build, and live `clamav/clamav` container execution could not be completed locally because host drive `C:` reached `0 MB` free space (halting Docker Desktop's WSL2 VHDX). Additionally, all ML models (`v1`/`v2`/`v3`) remain trained solely on synthetic data (`stage="experimental"`) with no real-world consented hiring dataset or demographic fairness validation.

---

## 2. Detailed Remediation Matrix (F-04 through F-12 & F-14)

| Finding | Severity | Area | Status | Root-Cause Fix Summary | Primary Verification Evidence |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **F-04** | P1 | Docker builds & Compose healthchecks/networking | **PARTIALLY RESOLVED** | Added `.dockerignore`; fixed `Dockerfile.backend` (`README.md`, `libpq5`, non-root `appuser`, `STOPSIGNAL SIGTERM`); migrated `Dockerfile.gpu` to `nvidia/cuda:12.4.1-runtime-ubuntu24.04` (native Python 3.12 + `cu124` PyTorch + non-root `mluser`); configured per-service healthchecks (`/ready`, `celery inspect ping`, `mlflow /health`), `internal_net`/`edge_net` segmentation, shared `tip-backend:latest` image tag, and prod secret/port lockdown in `docker-compose.prod.yml`. | `Dockerfile.backend` (`sha256:81fbd9bb`) & `Dockerfile.frontend` (`sha256:58c02b9c`) built; `docker compose config --quiet` passed for dev/prod/gpu. Full `compose up` & GPU image build blocked locally by `0 MB` free on `C:`. |
| **F-05** | P1 | DB concurrency, optimistic locking, idempotency & Alembic migrations | **INTEGRATION VERIFIED** | Replaced read-then-write refresh rotation with atomic `UPDATE refresh_tokens SET revoked_at=:now WHERE id=:id AND revoked_at IS NULL` + family revocation; replaced candidate/job updates with atomic `WHERE version = :expected_version`; added durable `IdempotencyKey.status` + `MatchingResult` unique constraint in forward migration `0003_f05_f06_concurrency` using `op.f()` constraint naming; preserved historical `0001_initial_schema.py`. | Live PostgreSQL 16 (`postgres:16-alpine`) multi-connection tests passed (`refresh=['ok','auth_error']`, `optlock=['conflict','ok']`, `idem=['conflict','reserved']`, `owner=['ok','ConflictError']`, Alembic `upgrade -> downgrade -> upgrade`); SQLite round-trip passed. |
| **F-06** | P1 | Redis outage handling & Celery idempotency | **INTEGRATION VERIFIED** | Upgraded `redis>=6.1.0,<8.0.0` (Kombu 5.7 compatibility); set safe default `celery_task_always_eager=False`; added bounded Kombu broker/socket timeouts + explicit `connection_for_write(..., connect_timeout=2)` / `ensure_connection(max_retries=0)` failing fast with HTTP `503` on outage; added early-exit + `IntegrityError` deduplication backed by DB uniqueness on `matching_results`. | `test_f06_celery_redelivery_is_idempotent_and_broker_outage_fails_fast` passed (`503` in `<5s`, 0 duplicate results); live Redis 7 Kombu broker connect passed (`264.2 ms`). Live SIGKILL worker crash chaos test deferred to staging. |
| **F-07** | P1 | Frontend concurrent JWT refresh stampede | **RESOLVED** | Implemented single-flight `inflightRefresh` Promise, `authSessionEpoch` logout-in-flight race guard, cross-tab Web Locks API (`navigator.locks`) + `BroadcastChannel` synchronization, non-refreshable auth-path exclusion, at-most-once retry, and `tip:auth-expired` listener in `AuthContext`. | `frontend/src/__tests__/authRefresh.test.ts` (6 concurrency/cross-tab tests; `9/9` frontend tests passed), `tsc --noEmit`, `npm run build` (`677.98 kB`). |
| **F-08** | P1 | Model B training-serving feature skew | **RESOLVED** | Built canonical `ml/features/ranking_contract.py` (`ranking_feature_contract:v2`, SHA-256 `07acf828...`); replaced training proxy with 3-fold OOF Model A features on train and exact registered `matching:v2` on val/test/serving; retrained immutable **`ranking:v3`** (`experimental`, `feature_contract_compatible=True`, `test.ndcg_at_5=0.9952`, `map=0.9962`). | `test_f08_ranking_feature_contract_validation_and_training_serving_parity` passed (`sim_mae=0.0`, `conf_mae=0.0`); independent recomputation matched (`abs < 1e-4`); live two-process serving confirmed `ranking:v3`. |
| **F-09** | P1 | MLflow Windows file URI handling | **RESOLVED** | Added `normalize_mlflow_tracking_uri()` (`urllib.parse.urlparse` + `url2pathname`), stale active-run cleanup, explicit `tracking_status` / `last_error` reporting (no silent exception swallowing), and bounded HTTP timeouts (`10s`, `1` retry). | `test_f09_mlflow_uri_normalization_and_four_sequential_runs` passed (4 distinct non-null Run IDs on Windows + failure diagnostic); live `ranking:v3` logged MLflow Run ID `88d4fd21df004ded8d9bb22cd315fef3`. |
| **F-10** | P1 | Remote inference routing & service JWT authentication | **INTEGRATION VERIFIED** | Created `backend/app/core/service_auth.py` (HS256 short-lived service JWTs with `iss`, `aud`, `scope`, `jti`) and `ml/inference/client.py` (`RemoteInferenceClient`, bounded `httpx` pool, zero silent local fallback); hardened `ml/inference/server.py` `/v1/*` with `require_service_auth` and safe override-aware lifespan; wired `INFERENCE_MODE=remote` into FastAPI lifespan and Celery workers. | `test_f10_remote_inference_authentication_and_routing` passed (`401`/`403` auth matrix + routing); live 2-process TCP run (`artifacts/live_remote_inference_benchmark.json`) passed `401` check + all 4 models + `75/75` benchmark requests. |
| **F-11** | P1 | Resume security (ClamAV, DOCX ZIP-bomb, PDF) & PII protection | **PARTIALLY RESOLVED** | Added native TCP `ClamAVScanner` (`zINSTREAM\0`, fail-closed `503` in prod when unreachable); quarantined upload before scanning/parsing; added DOCX ZIP-bomb/ratio/entry-count/traversal/encrypted/XXE guards; integrated `pypdf` (`5.9.0`) for compressed PDF extraction + `requires_ocr` flag; extended PII anonymization to child `CandidateExperience`, `CandidateEducation`, and `MatchingResult.explanation_json`; added bare JWT log redaction. | `test_f11_clamav_tcp_instream_docx_zip_bomb_pdf_and_full_pii_anonymization` passed against live local TCP mock `clamd`. Full `clamav/clamav` container signature scan deferred to staging (`C:` disk limit). |
| **F-12** | P1 | `CrossAttentionMatcher` disconnected from training/serving | **RESOLVED** | Routed `pair_similarity=out["similarity_score"]` into `InfoNCELoss` supervised pair-matching objective so all `14/14` `CrossAttentionMatcher` parameters train with non-zero gradients; activated Stage-2 cross-attention reranking inside `InferenceEngine.batch_match()` with `cross_attention_reranked: true`. | `test_f12_cross_attention_receives_nonzero_gradients_and_serves` passed (`14/14` non-zero gradients + trained `v2_ca` served via `InferenceEngine`). |
| **F-14** | P2 | Distributed rate limiting & proxy IP trust | **INTEGRATION VERIFIED** | Implemented `backend/app/core/rate_limit.py` with atomic Redis Lua sliding-window counter, trusted-proxy CIDR validation (`TRUSTED_PROXIES`), SHA-256 hashed bucket keys, fail-closed `503` on sensitive auth/upload/ML routes in production during Redis outage, and bounded LRU memory fallback (`50,000` keys). | `test_f14_trusted_proxy_ip_resolution_lru_cap_and_redis_fail_closed` passed; live Redis 7 2-replica integration test passed (`pttl_ms=4998`, shared enforcement across 2 independent instances). |

---

## 3. Infrastructure & Container Verification (F-04)

### Changes Implemented
- **`.dockerignore`**: Excludes `.git`, `.venv`, `.env*`, `models_store`, `mlruns`, `frontend/node_modules`, `artifacts`, and caches from Docker build contexts.
- **`infrastructure/docker/Dockerfile.backend`**: Multi-stage `python:3.12-slim` build copying `README.md` + `pyproject.toml` + `requirements-ml.txt`, installing `libpq5`, creating `/app/models_store`, `/app/mlruns`, `/app/artifacts/uploads` owned by non-root `appuser`, and setting `STOPSIGNAL SIGTERM`.
- **`infrastructure/docker/Dockerfile.gpu`**: Migrated base from Ubuntu 22.04 to `nvidia/cuda:12.4.1-runtime-ubuntu24.04` (native `python3.12` + `cu124` PyTorch wheels), multi-stage venv isolation, non-root `mluser`, and `STOPSIGNAL SIGTERM`.
- **`docker-compose.yml` & `docker-compose.prod.yml`**:
  - Unified Python services (`backend`, `ml-inference`, `celery-worker`, `mlflow`) onto shared `image: tip-backend:latest` (built once by `backend`) to prevent duplicate BuildKit unpacking.
  - Replaced inherited port-8000 healthchecks with accurate per-service probes: `backend /ready`, `ml-inference /ready`, `celery-worker` (`celery inspect ping --timeout 5`), `mlflow /health`, `frontend` (`wget http://127.0.0.1/`), `nginx /health`, `prometheus /-/healthy`, `grafana /api/health`.
  - Segmented `internal_net` vs. `edge_net`; `docker-compose.prod.yml` sets `internal: true` on `internal_net`, enforces required secrets (`POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, `INFERENCE_SERVICE_SECRET`), sets `INFERENCE_MODE=remote`, `RATE_LIMIT_BACKEND=redis`, `CLAMAV_ENABLED=true`, and clears host port exposures on internal services.

### Verified vs. Unverified
- **Verified:**
  - `docker build -f infrastructure/docker/Dockerfile.backend -t tip-backend:hardened .` succeeded (`sha256:81fbd9bb...`).
  - `docker build -f infrastructure/docker/Dockerfile.frontend -t tip-frontend:hardened .` succeeded (`sha256:58c02b9c...`).
  - `docker compose config --quiet` passed for base, `docker-compose.prod.yml` (verified fail-closed missing-secret rejection when `INFERENCE_SERVICE_SECRET` is unset, and valid pass when set), and `docker-compose.gpu.yml`.
- **Unverified Locally:**
  - Full 8-service `docker compose up` runtime and `Dockerfile.gpu` CUDA container build/runtime (host GPU: `NVIDIA GeForce GTX 1650`, 4 GB VRAM, Driver `581.83`) were not completed because host drive `C:` hit `0 MB` free space during Docker Desktop's earlier parallel image unpack, shutting down the WSL2 Docker engine. Must be executed in a Linux CI/staging host with >=25 GB free disk.

---

## 4. Database Concurrency, Migrations & Reliability Verification (F-05, F-06)

### Live PostgreSQL 16 + Redis 7 Integration Evidence (`artifacts/pg16_redis7_integration_results.json`)
Executed via `scripts/verify_postgres_redis_integration.py` against real containerized `postgres:16-alpine` (driver `postgresql+psycopg`) and `redis:7-alpine`:
1. **`postgres_alembic_upgrade_downgrade_upgrade`**: **PASS** — Verified full `upgrade head` (`0001` → `0002` → `0003_f05_f06_concurrency`) → `downgrade base` → `upgrade head` on live PostgreSQL 16 (and independently on SQLite via `test_alembic_upgrade_and_downgrade_migrations`). Caught and fixed a real PostgreSQL `VARCHAR(32)` `alembic_version` truncation bug (shortened revision ID to `0003_f05_f06_concurrency`) and SQLite check-constraint double-prefixing (`op.f()`).
2. **`postgres_concurrent_refresh_rotation`**: **PASS (`['ok', 'auth_error']`)** — Two concurrent threads submitting the same refresh token across separate PostgreSQL connections resulted in exactly one success, one `AuthenticationError`, and **0 active tokens remaining** in the compromised token family.
3. **`postgres_concurrent_optimistic_locking`**: **PASS (`['conflict', 'ok']`)** — Two concurrent candidate updates supplying the same `expected_version` resulted in exactly one update and one `ConflictError` (`409`).
4. **`postgres_concurrent_idempotency_reservation`**: **PASS (`['conflict', 'reserved']`)** — Two concurrent reservations for the same `(organization_id, scope, idempotency_key)` under PostgreSQL `UNIQUE` constraints produced exactly one reservation and one conflict.
5. **`postgres_concurrent_ownership_transfer` (F-02 Regression)**: **PASS (`['ok', 'ConflictError']`)** — Concurrent ownership transfers safely preserved single-owner consistency.
6. **`redis7_celery_kombu_broker_connect`**: **PASS (`264.2 ms`)** — Caught and fixed a real `kombu 5.7.0` incompatibility (`redis<6.0.0` crashed at transport layer; upgraded `pyproject.toml` to `redis>=6.1.0,<8.0.0` and verified with `redis 7.4.1`).
7. **`redis7_distributed_rate_limit_two_replicas`**: **PASS (`pttl_ms=4998`)** — Two independent `RedisSlidingWindowRateLimiter` instances sharing Redis 7 accurately enforced the global sliding-window budget across simulated replicas.

### Historical Migration Safety Note (`0001_initial_schema.py`)
`0001_initial_schema.py` was preserved intact so already-initialized environments remain revision-consistent; all F-05/F-06 schema additions (`idempotency_keys.status`, check constraint `ck_idempotency_keys_idem_valid_status`, and unique constraint `uq_matching_results_request_candidate`) are delivered as explicit, reversible Alembic DDL in `backend/alembic/versions/0003_f05_f06_concurrency_idempotency.py`.

---

## 5. ML Model Serving, Feature Contract, MLflow & Cross-Attention (F-08, F-09, F-10, F-12)

### F-08: Model B Canonical Feature Contract & `ranking:v3`
- Introduced `ml/features/ranking_contract.py` (`ranking_feature_contract:v2`, schema SHA-256 `07acf82857c11cf8fb7ca42ec60499a088e35cbfd591cce2ad14453336944cdc`) with strict validation (`validate_ranking_feature_matrix`) rejecting wrong column counts, NaN/Inf values, or version mismatches.
- Updated `ml/training/train.py`, `ml/training/evaluate.py`, `ml/inference/engine.py`, and `configs/ranking.yaml` so Model B trains on 3-fold out-of-fold (OOF) Model A similarity & Platt-calibrated confidence on `train` and exact registered `matching:v2` predictions on `val`, `test`, and online serving.
- Retrained immutable **`models_store/ranking/v3`** (preserving historical `v1` and `v2` untouched):
  - **Artifact SHA-256:** `825ed90e14f13533d5666132279212c44f8452b94f561836b298c73958f85ccd`
  - **MLflow Run ID:** `88d4fd21df004ded8d9bb22cd315fef3`
  - **Lifecycle Stage:** `experimental` (`governance.feature_contract_compatible=True`, `production_eligible=False` under F-03 synthetic data gate)
  - **Candidate-Disjoint Test Metrics (44 evaluable groups):** `NDCG@5 = 0.9952`, `NDCG@10 = 0.9952`, `MRR = 1.0000`, `MAP = 0.9962` (vs. Classical GBDT `NDCG@5 = 0.9964`, `MAP = 1.0000`)
  - **Offline-vs-Online Parity:** Verified `sim_mae = 0.0` and `conf_mae = 0.0` (`test_f08`).

### F-09: MLflow Windows File URI & Observable Tracking
- `normalize_mlflow_tracking_uri()` parses local paths, `file:./...`, `file:///D:/...`, and remote `http(s)://` URIs cleanly via `urllib.parse.urlparse` + `url2pathname`, eliminating `WinError 161` on Windows.
- Bounded HTTP timeouts (`MLFLOW_HTTP_REQUEST_TIMEOUT=10`, `MLFLOW_HTTP_REQUEST_MAX_RETRIES=1`), stale active-run cleanup, and explicit `tracking_status` / `last_error` reporting prevent silent tracking loss or indefinite hangs.

### F-10: Remote Inference Routing & Service-to-Service Auth
- `INFERENCE_MODE=remote` instantiates `RemoteInferenceClient` (`ml/inference/client.py`) in both FastAPI lifespan (`backend/app/main.py`) and Celery tasks (`backend/app/workers/tasks.py`) with zero silent fallback to in-process weights.
- `ml/inference/server.py` enforces `require_service_auth` on `/v1/match/batch`, `/v1/rank`, `/v1/skill-gaps`, and `/v1/career-path`, validating HS256 service JWTs (`iss=tip-backend`, `aud=tip-ml-inference`, `scope=ml:infer`, `exp`, `jti`).
- Verified live across two independent OS processes (`artifacts/live_remote_inference_benchmark.json`): direct unauthenticated call rejected with `401`, `/api/v1/ml/health` reported `mode: "remote"` with `4` loaded models, and all 4 models served cleanly (`ranking:v3` active).

### F-12: `CrossAttentionMatcher` Training & Two-Stage Serving
- Wired `pair_similarity=out["similarity_score"]` into `InfoNCELoss` so `CrossAttentionMatcher` receives finite non-zero gradients on **14/14 parameters**.
- Wired Stage-2 cross-attention reranking into `InferenceEngine.batch_match()` when `model.cross_attention is not None`, exposing `cross_attention_reranked: true` in match responses.

---

## 6. Security Hardening Verification (F-01, F-02, F-07, F-10, F-11, F-14)

- **Preserved F-01 & F-02:** `test_f01_global_model_promotion.py` and `test_f02_rbac_invitations_ownership.py` passed with zero modifications to security invariants.
- **F-07 Frontend Single-Flight Refresh:** `frontend/src/api/client.ts` serializes concurrent `401` refreshes via an in-tab single-flight Promise + cross-tab Web Locks (`navigator.locks`) & `BroadcastChannel`, guards against logout-in-flight races via `authSessionEpoch`, enforces at-most-once retries, and skips auth endpoints. Verified by 6 Vitest concurrency tests (`authRefresh.test.ts`).
- **F-11 Resume Security & PII Protection:**
  - Native TCP `ClamAVScanner` streams upload chunks via `zINSTREAM\0` to `CLAMAV_HOST:CLAMAV_PORT` and fails closed with HTTP `503` in production if `clamd` is unreachable. Uploads are quarantined, scanned, validated (size + extension + magic bytes), and only then parsed.
  - DOCX parser enforces ZIP archive limits (max 200 entries, max 25 MB uncompressed, max 100x compression ratio), rejects path-traversal entries (`../`), encrypted archives, and XML DOCTYPE/ENTITY (XXE).
  - PDF parser uses `pypdf` (`5.9.0`) for compressed `FlateDecode` streams and sets `requires_ocr: true` on image-only/scanned PDFs without readable text.
  - Candidate anonymization (`DELETE /api/v1/candidates/{id}`) scrubs parent PII, child `CandidateExperience` descriptions/companies, child `CandidateEducation` institutions, `MatchingResult.explanation_json`, and deletes stored resume files.
  - Structured JSON logger (`backend/app/core/logging.py`) now redacts bare JWTs (`eyJ...`) in addition to emails, phone numbers, and bearer headers.
- **F-14 Distributed Rate Limiting:** `RedisSlidingWindowRateLimiter` executes an atomic Lua sliding-window script on Redis, resolves client IPs strictly through `TRUSTED_PROXIES` CIDR validation (ignoring spoofed `X-Forwarded-For` from untrusted peers), SHA-256 hashes rate-limit keys (zero IP/user PII in Redis keys), fails closed (`503`) on sensitive auth/upload/ML endpoints in production when Redis is unavailable, and bounds in-memory fallback to `50,000` LRU entries.

---

## 7. Automated Testing & Static Analysis Summary

| Check | Command | Observed Result |
| :--- | :--- | :--- |
| Full ML + Backend Pytest | `pytest ml/tests backend/tests -v` | **39 passed, 0 failed, 1 skipped** (CUDA on CPU wheel) |
| Frontend Typecheck | `cd frontend && npm run lint` (`tsc --noEmit`) | **PASS (0 errors)** |
| Frontend Unit & Concurrency Tests | `cd frontend && npm test` (Vitest) | **PASS (2 files, 9/9 tests)** |
| Frontend Production Build | `cd frontend && npm run build` | **PASS (`677.98 kB` JS bundle)** |
| Python Linter | `ruff check backend ml scripts` | **PASS (0 errors)** |
| Python Static Type Check | `mypy backend/app ml` | **PASS (0 errors in 82 source files)** |
| Live PostgreSQL 16 + Redis 7 Suite | `python scripts/verify_postgres_redis_integration.py` | **PASS (7/7 checks)** |
| Live 2-Process Remote Inference Suite | `python scripts/verify_remote_inference_live_bench.py` | **PASS (all checks + 75/75 benchmark requests)** |
| Docker Image Builds | `docker build Dockerfile.backend / Dockerfile.frontend` | **PASS (both images built)** |
| Compose Config Validation | `docker compose config --quiet` (dev / prod / gpu) | **PASS (all 3 overlays valid)** |

---

## 8. Performance & Latency Measurements

Measured live on Windows 11 (`12` logical CPUs, Python `3.12.10`, CPU PyTorch) across two live OS processes (`ml.inference.server:app` + `backend.app.main:app`, `INFERENCE_MODE=remote`, `artifacts/live_remote_inference_benchmark.json`):

- **Cold Start:** `ml-inference` `/ready` (4 models loaded) = **12,926.75 ms**; `backend` `/ready` = **14,596.58 ms**.
- **Backend → Remote Single Match (`20x`, c=1):** Mean **33.67 ms**, P50 **33.45 ms**, P95 **41.98 ms**, P99 **47.76 ms**, **29.70 RPS**, **0 errors**.
- **Backend → Remote Ranking (`15x`, 3 candidates, `ranking:v3`, c=1):** Mean **40.09 ms**, P50 **37.31 ms**, P95 **46.74 ms**, P99 **75.96 ms**, **24.94 RPS**, **0 errors**.
- **Direct Authenticated `ml-inference` Concurrent Match (`40x`, c=8):** Mean **19.35 ms**, P50 **13.05 ms**, P95 **41.96 ms**, P99 **53.98 ms**, **0 errors**.

*Limitation:* Full multi-worker PostgreSQL 16 + Redis 7 + Nginx load testing and CUDA GPU container benchmarks remain to be executed in a Linux staging environment.

---

## 9. Remaining Risks & Pre-Production Blockers

1. **No Real-World Consented Hiring Dataset or Fairness Validation (P0 ML Blocker — F-03):** All four registered models (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`) are trained solely on synthetic benchmark data and remain locked in `stage="experimental"`. Real-world predictive accuracy, calibration on real candidate outcomes, and demographic disparate-impact / fairness audits have **not** been performed.
2. **Full Multi-Container Docker Compose & GPU Container Verification Pending (P1 Infra Gap — F-04):** While `Dockerfile.backend` and `Dockerfile.frontend` built cleanly and Compose configs validated, end-to-end 8-container startup, live Celery worker SIGKILL crash recovery (F-06), and `Dockerfile.gpu` CUDA execution on an NVIDIA GPU container runtime must be verified in a Linux CI/staging host with adequate disk space.
3. **Live Containerized ClamAV Daemon Verification Pending (P1 Security Gap — F-11):** `ClamAVScanner` was verified against a live local TCP `zINSTREAM` mock; staging must deploy an actual `clamav/clamav` container with updated CVD virus signatures and validate EICAR rejection end-to-end.
4. **TLS Termination, External Secret Management & Prod Ingress:** Production deployment requires TLS 1.3 + HSTS termination at ingress/load balancer and injecting secrets (`JWT_SECRET_KEY`, `INFERENCE_SERVICE_SECRET`, DB/Redis credentials) from a dedicated secret manager.

---

## 10. Deployment Readiness Verdict

**`NOT READY FOR PRODUCTION — BLOCKERS REMAIN.`**

**Justification:** Engineering, security, concurrency, remote-serving, feature-contract, and reliability hardening across **F-04 through F-12 and F-14** has been substantially implemented and backed by automated, PostgreSQL 16, Redis 7, and live two-process verification while preserving all **F-01 / F-02 / F-03** controls. However, production deployment remains blocked until: (1) models are trained, calibrated, and fairness-audited on consented real-world data rather than synthetic benchmarks (currently locked in `experimental`), (2) full multi-container Docker Compose startup, GPU CUDA container runtime, and live `clamav/clamav` daemon scanning are verified in a Linux staging environment, and (3) TLS termination and secret management are provisioned for the target cluster.
