# Independent Principal Engineering Production-Readiness Audit Report

**Target System**: Talent Intelligence Platform (`d:\talent-intelligence-platform`)
**Audited Git Revision**: `d592967` (`main`, clean working tree at audit start)
**Audit Date**: 2026-12-28
**Audit Mode**: Strict read-only forensic inspection + isolated non-destructive execution (zero modifications to application code, tests, configs, schemas, or existing ML artifacts)

---

## 1. Executive Summary

- **Overall Verdict**: **NOT READY FOR PRODUCTION**
- **Production Readiness Status**: **BLOCKED** — suitable only for internal engineering development and controlled local demos until P0/P1 security, ML integrity, concurrency, and container build blockers are resolved and verified against live PostgreSQL 16, Redis, Docker, and real-world data.
- **Claim Verification Totals (36 audited report claims)**:
  - **VERIFIED**: 16
  - **PARTIALLY VERIFIED**: 12
  - **NOT VERIFIED**: 4
  - **CONTRADICTED**: 4
- **Confirmed Findings by Severity**:
  - **P0 — Critical**: 3
  - **P1 — High**: 9
  - **P2 — Medium**: 7
  - **P3 — Low**: 4

The repository is a substantial, cleanly structured codebase (88% Python line coverage when properly isolated, 0 Ruff errors, 0 Mypy errors across 72 files, clean TypeScript/Vite build, and genuine custom PyTorch models whose saved checkpoints reproduce the reported synthetic numbers). However, skeptical forensic verification exposed **material security vulnerabilities**, **severe ML data leakage and training-serving skew**, **silent MLflow failure**, **broken Dockerfiles that cannot build**, **unwired configuration claims**, **PostgreSQL/Celery concurrency races**, and a **live test/worker hang when `.env` is present without Redis**.

---

## 2. Final Verdict

**Verdict: `NOT READY FOR PRODUCTION.`**

**Justification**:
1. **Multi-tenant security boundaries are breached at two endpoints**: any tenant's `owner`/`admin`/`ml_engineer` can globally mutate production ML models for all other tenants (`POST /api/v1/ml/models/promote`), and an `admin` can escalate privileges to `owner` or silently co-opt/enumerate users from other tenants via `POST /api/v1/organizations/members`.
2. **ML evaluation integrity is compromised**: `92.5%` of test pairs leak training `candidate_id`s, the WordPiece tokenizer is fitted on validation and test texts, Models B and C learn circular synthetic formulas, Model B suffers major training-serving feature skew (`sim_mae=0.4977`, `conf_mae=0.3684`), `CrossAttentionMatcher` receives `0/14` gradients and is bypassed during serving, and synthetic-only models are tagged `production` in `registry_index.json` (while contradicting `manifest.json`, which still says `staging`).
3. **Deployment artifacts will fail on first build**: both `Dockerfile.backend` and `Dockerfile.gpu` omit `README.md` required by `pyproject.toml:9`, and `Dockerfile.gpu` requests `python3.12` on `ubuntu22.04` where it does not exist in standard apt repositories.
4. **Core production dependencies remain unverified**: live PostgreSQL 16 transactions/locks, live Redis + Celery brokered workers, Docker multi-container networking, and CUDA GPU execution have never been executed.

---

## 3. Claim-by-Claim Verification Matrix

| # | Report Claim | Status | Evidence | Remaining Gap |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Backend modular monolith (`API -> Service -> Repository -> ORM`) | **PARTIALLY VERIFIED** | Most routes delegate to services; however `backend/app/api/deps.py:11-19` and `backend/app/api/v1/organizations.py:6-13,114-156` import SQLAlchemy `select` & ORM models (`User`, `Membership`, `Organization`) and run DB queries directly in the API layer. | Extract auth/org queries into dedicated services/repositories. |
| 2 | Independent `ml/` package with zero dependency on `backend/` | **VERIFIED** | AST scan across all `ml/**/*.py` confirmed **0** imports of `backend.*`. | None. |
| 3 | Training separated from online inference; `INFERENCE_MODE=remote` supported | **CONTRADICTED** | Standalone `ml/inference/server.py` exists and boots (`/ready=200`), **but** `inference_mode` and `inference_service_url` in `backend/app/core/config.py:64-65` are dead fields with **0** references in `backend/app/`. Setting `INFERENCE_MODE=remote` silently runs local in-process inference. | Implement HTTP client adapter in backend and authenticate `ml/inference/server.py`. |
| 4 | React + TypeScript + Vite + TanStack Query + Tailwind with 14 views | **VERIFIED** | All 14 `.tsx` pages exist under `frontend/src/pages/` and are routed in `frontend/src/App.tsx:41-68`. `tsc --noEmit` (0 errors) and `vitest run` (3/3 passed) reproduced. | Only 2/14 pages check `hasPermission`; only 4/14 show synthetic-origin awareness. |
| 5 | Mermaid architecture & DB diagrams + ADRs documented | **VERIFIED** | `docs/ARCHITECTURE.md`, `docs/DATABASE.md`, and `docs/DECISIONS.md` exist with valid Mermaid blocks and 7 ADRs. | ADR-001 (`remote` mode) and ADR-002 (`hf_pretrained` switch) describe unimplemented options. |
| 6 | Argon2id password hashing + JWT access tokens | **VERIFIED** | `backend/app/core/security.py:21-27,114-166` uses `argon2-cffi` Argon2id and `pyjwt` with required claims `["sub","org_id","role","exp","type"]`. | Login skips Argon2id when user not found (timing oracle). |
| 7 | Single-use refresh token rotation + reuse-attack family revocation | **PARTIALLY VERIFIED** | Logic exists in `backend/app/services/auth_service.py:153-204` and passes sequential SQLite test, **but** lacks row locking (`FOR UPDATE` / atomic conditional `UPDATE`) — vulnerable to concurrent rotation race under PostgreSQL `READ COMMITTED`. | Add atomic DB locking + frontend refresh deduplication mutex. |
| 8 | 5-role RBAC (13 permissions) & strict multi-tenant isolation | **CONTRADICTED** | `ROLE_PERMISSIONS` has 5 roles & 13 permissions (`security.py:30-103`) and Candidate/Job routes isolate by `organization_id`, **but**: (a) `POST /api/v1/ml/models/promote` lets ANY tenant mutate global production models for ALL tenants; (b) `POST /api/v1/organizations/members` lets `admin` create `owner` and silently attach/enumerate users from other tenants. | Restrict model promotion to platform super-admin or tenant-scoped registry; enforce role hierarchy and invite consent. |
| 9 | Normalized "18-table" schema + Alembic migrations | **PARTIALLY VERIFIED** | `Base.metadata.tables` actually defines **19** tables (not 18); `training_runs` and `model_versions` are dead tables never written/queried. `backend/alembic/versions/0001_initial_schema.py:22` uses mutable `Base.metadata.create_all()` instead of frozen DDL. | Freeze migration DDL; wire or remove dead tables; verify on PostgreSQL 16. |
| 10 | Optimistic concurrency locking (`expected_version`) | **PARTIALLY VERIFIED** | Sequential check in `talent_service.py:148-153,421-425` passes SQLite test, **but** check-then-increment in Python without `WHERE version = :expected` allows lost updates under concurrent writes. | Use atomic conditional `UPDATE ... WHERE version = :expected` and inspect `rowcount`. |
| 11 | Idempotency-Key support on matching endpoints | **PARTIALLY VERIFIED** | Sequential replay/conflict passes in `matching.py:66-103`, **but** `check_idempotency` and `store_idempotency` span **two separate DB transactions**, allowing concurrent duplicate executions and unhandled `IntegrityError` (500). | Claim key atomically inside a single transaction or `INSERT ... ON CONFLICT`. |
| 12 | Secure resume uploads (size, magic bytes, malware scan, prompt-injection, PDF/DOCX/TXT) | **PARTIALLY VERIFIED** | Size cap (`5 MiB`), extension/magic-byte check, and regex prompt-injection filter work on `.txt`. **However**: `MalwareScanner` (`security.py:213-222`) is only an EICAR/MZ/ELF stub; DOCX ZIP extraction lacks decompression bomb guard; PDF regex cannot parse compressed FlateDecode PDFs. | Integrate real `clamd`/ICAP, proper PDF parser (`pypdf`), and ZIP uncompressed-size guard. |
| 13 | Privacy anonymization / deletion workflows | **PARTIALLY VERIFIED** | `talent_service.py:242-270` deletes stored resume file and clears `full_name`/`email`/`phone`/`raw_resume_text`, **but** leaves `summary`, `location`, `experiences`, `education`, `parsed_metadata_json`, and `MatchingResult.explanation_json` untouched. | Scrub/anonymize all free-text & relational PII fields. |
| 14 | Celery async batch matching with observable task states | **PARTIALLY VERIFIED** | `tasks.py:42-130` updates `MatchingRequest.status` under eager mode, **but**: (a) hangs HTTP worker indefinitely when Redis is down (reproduced live during audit); (b) retry under `task_acks_late=True` inserts duplicate `MatchingResult` rows; (c) worker SIGKILL leaves status stuck in `running`. | Add broker connection timeout, idempotent task guard, unique `(matching_request_id, candidate_id)` constraint, and live Redis verification. |
| 15 | Model A: Dual-Encoder Transformer + InfoNCE + Hard Negatives + Platt Calibration | **PARTIALLY VERIFIED** | Transformer, InfoNCE, hard-negative margin term, learnable temp, and validation-only Platt head exist and reproduce test metrics (`ROC-AUC=0.9788`, `ECE=0.0463`). **However**: `CrossAttentionMatcher` gets `0/14` gradients under `InfoNCELoss` and is bypassed in `engine.py:487-490`; `backbone_type="hf_pretrained"` is unimplemented. | Wire cross-attention into loss & inference or remove dead option. |
| 16 | Model B: PyTorch LTR (Pointwise/Pairwise/Listwise) + GBDT baseline | **PARTIALLY VERIFIED** | All 3 losses and GBDT baseline exist and reproduce (`NDCG@5=0.9967` vs `0.9989`), **but** suffers major training-serving skew (`sim_mae=0.4977`, `conf_mae=0.3684`) and circular synthetic rubric features. | Train Model B on out-of-fold Model A predictions; evaluate on real non-circular labels. |
| 17 | Model C: Skill Gap Network + ESCO/O*NET grounded transferability | **PARTIALLY VERIFIED** | Network trains and reproduces (`Micro-F1=0.8264`), and inference masks transfers to taxonomy edges. **However**: target is a deterministic boolean formula of inputs, and inference ignores neural gap predictions to use exact Python set membership (`engine.py:648-680`). | Clarify hybrid rule+model role or train on real proficiency/endorsement labels. |
| 18 | Model D: Multi-Label Career Path Recommender (`is_hiring_probability=False`) | **VERIFIED** | Multi-label PyTorch model reproduces (`Micro-F1=0.9608`, `mAP=0.9372`, `Recall@5=0.9865`) and enforces `is_hiring_probability: False` + disclaimer in `engine.py:756,774`. | Evaluate on real historical career transition trajectories. |
| 19 | Leak-free train/val/test splitting | **CONTRADICTED** | `job_id` has 0 overlap across splits, **but** **`92.5%` (222/240) of test pairs contain `candidate_id`s already seen in training**, and `TalentTokenizer` is fitted on all splits (`train` + `val` + `test`) in `ml/training/train.py:187-190`. | Implement disjoint candidate+job splits (or 2D cold-start split) and fit tokenizer strictly on `train`. |
| 20 | ESCO v1.1 / O*NET 28.x aligned taxonomy | **PARTIALLY VERIFIED** | `data/taxonomy/talent_taxonomy.json` has 64 skills, 14 occupations, 134 transfer edges. **However**: IDs (`ESCO-SK-PY`, `ONET-15-2051-ML`) are locally invented aliases, not official ESCO UUID URIs or exact O*NET SOC records; edges are manually authored heuristics. | Import official ESCO/O*NET datasets with verbatim URI attribution and CC BY 4.0 notices. |
| 21 | Reproducible metric reproduction from saved checkpoints | **VERIFIED** | Read-only evaluation of `models_store/*/v1/model.pt` reproduced every reported metric to 4 decimal places (`ROC-AUC=0.9788`, `NDCG@5=0.9967`, `SG F1=0.8264`, `CP F1=0.9608`), and all 4 SHA-256 checksums matched. | Metrics reflect synthetic data with candidate leakage, not real-world performance. |
| 22 | MLflow experiment tracking working | **PARTIALLY VERIFIED** | Worked only for Model A (`af7c0e6498414753a9a72cd1a165973a`); **failed silently** for Models B, C, D (`mlflow_run_id: null`) due to `WinError 161` in `ml/training/utils.py:173-184`. | Fix `file:///` URI parsing and never silently swallow tracking exceptions. |
| 23 | Immutable Model Registry with SHA-256 verification & stage governance | **PARTIALLY VERIFIED** | SHA-256 check and prod overwrite guard work, **but**: `promote_to_production()` leaves `manifest.json` stale (`"stage": "staging"` vs `registry_index.json` `"production"`); no explicit rollback API; synthetic-only models are promoted directly to `"production"`. | Sync `manifest.json`, add rollback, block promoting synthetic models to `production`. |
| 24 | DVC pipeline (`dvc.yaml`) | **PARTIALLY VERIFIED** | `dvc.yaml` is syntactically valid YAML referencing working CLIs, **but** `dvc` is not installed in `.venv` (`ml-extra`) and `dvc repro` was never executed. | Run `dvc repro` in CI/staging with remote artifact storage. |
| 25 | Drift detection (PSI, KS, Wasserstein, embedding cosine shift) | **PARTIALLY VERIFIED** | Math implemented in `ml/monitoring/drift.py`, **but** live `mlops_service.py:85-95` never wires input feature or embedding drift, and computes 10-bin PSI with as few as `2` samples (guaranteeing false-positive `critical` alerts). | Enforce minimum sample size (≥ 100–200), wire feature/embedding drift, implement norm shift or fix docstring. |
| 26 | Prometheus metrics & Grafana dashboards + OpenTelemetry | **PARTIALLY VERIFIED** | `/metrics` serves HTTP & 4 ML metrics and Grafana JSON is valid, **but** 5 declared Prometheus metrics (`DB_QUERY_LATENCY_SECONDS`, `REDIS_LATENCY_SECONDS`, `CELERY_QUEUE_DEPTH`, `ML_DATA_QUALITY_FAILURES_TOTAL`, `ML_GPU_MEMORY_USED_BYTES`) are **never instrumented**; OTel is untested (`52%` cov). | Instrument missing metrics and verify live OTel export. |
| 27 | Structured JSON logging with PII redaction | **VERIFIED** | `backend/app/core/logging.py` redacts emails, phones, bearer tokens, and sensitive keys; verified in unit tests and live stdout logs. | Add redaction for JWTs without `Bearer ` prefix and free-text names in errors. |
| 28 | Dockerfiles & Docker Compose (dev, prod, GPU) | **CONTRADICTED** | Static inspection proved `Dockerfile.backend` and `Dockerfile.gpu` **cannot build** (missing `README.md` needed by `pyproject.toml:9`; `python3.12` unavailable on `ubuntu22.04` in `Dockerfile.gpu`), and `docker-compose.yml` inherits port-8000 healthcheck onto non-8000 containers. | Fix Dockerfiles, override per-service healthchecks, run `docker compose up` verification. |
| 29 | GitHub Actions CI workflow (`.github/workflows/ci.yml`) | **PARTIALLY VERIFIED** | Covers ruff, mypy, pytest, alembic, frontend build/test, and Docker build; **however** Docker build job will fail (see #28), no PostgreSQL service is tested, and no security scanner (`bandit`/`pip-audit`/`npm audit`) is configured. | Fix Dockerfiles, add Postgres service & security scan jobs. |
| 30 | Pytest (`22 passed, 1 skipped`), Ruff (0 errors), Mypy (0 errors / 72 files) | **PARTIALLY VERIFIED** | Ruff (0 errors) and Mypy (0 errors / 72 files) reproduced immediately. Pytest **hung indefinitely** out-of-the-box due to local `.env` (`CELERY_TASK_ALWAYS_EAGER=false`), and only passed (`22 passed, 1 skipped`, 88% cov) after explicitly setting `CELERY_TASK_ALWAYS_EAGER=true`. | Isolate `celery_app.conf.task_always_eager` inside `backend/tests/conftest.py`. |
| 31 | Frontend build (`676.85 kB` JS) & Vitest (`3/3 passed`) | **VERIFIED** | `frontend/dist/assets/index-D0jk17HK.js` = `676,900` bytes (`676.9 kB`); `npm run lint` and `npm test` independently passed (`3/3`). | Only 3 tests cover 14 pages; zero tests for API error handling, token refresh, or data pages. |
| 32 | Local CPU benchmark results & methodology | **PARTIALLY VERIFIED** | `artifacts/benchmark_results.json` matches reported numbers, **but** `ranking_32_candidates` ran on 100% cached embeddings (cache was not cleared), `api_matching_score_4_threads` hit one cached pair on ASGI `TestClient` + SQLite, and `throughput_rps` computed `1000/mean_ms` instead of true concurrent wall-clock RPS. | Fix benchmark methodology and run Locust against real multi-worker API + PostgreSQL. |
| 33 | Live PostgreSQL 16 concurrency & migration compatibility | **NOT VERIFIED** | All tests and migrations ran exclusively on SQLite. | Execute Alembic + concurrency/lock tests against live PostgreSQL 16. |
| 34 | Live Redis + distributed Celery worker execution | **NOT VERIFIED** | All tasks ran in eager mode; Redis was never connected. | Verify live Redis broker + Celery worker + crash recovery. |
| 35 | CUDA GPU execution on GTX 1650 (4 GB VRAM) | **NOT VERIFIED** | Local venv has `torch 2.16.0+cpu`; GPU test skipped (`1 skipped`); `Dockerfile.gpu` is unbuildable. | Fix `Dockerfile.gpu` and run GPU memory/AMP verification on target GPU. |
| 36 | Real-world hiring accuracy & fairness validation | **NOT VERIFIED** | All 4 models trained exclusively on synthetic rubric data (`syn-s42-32f433896a`). | Train and audit on real licensed/proprietary data with subgroup fairness tests. |

---

## 4. Confirmed Findings

### P0 — Critical Blockers

#### F-01 [P0]: Cross-Tenant Global Model Promotion Privilege Escalation
- **Component**: Backend API / MLOps Registry
- **Files**: `backend/app/api/v1/ml_ops.py:39-51`, `backend/app/services/mlops_service.py:44-63`, `backend/app/core/security.py:55-96`
- **Reproduction**: Register two tenants (Org A and Org B). Org A's `owner` (or `admin`/`ml_engineer`) calls `POST /api/v1/ml/models/promote` with `{"model_name": "matching", "version": "v2"}`.
- **Actual Behavior**: `ModelRegistry` (`models_store/registry_index.json`) is global across all tenants. Any newly self-registered tenant's `owner` immediately mutates the active `production` model served to **every other tenant** on the platform.
- **Expected Behavior**: Global model lifecycle operations must be restricted to platform-level super-administrators, OR model registry stage pointers must be tenant-scoped.
- **Root Cause**: Tenant-scoped `Permission.ML_MANAGE` guards a global singleton filesystem registry.
- **Impact**: Complete multi-tenant integrity breach; any tenant can degrade or hijack ML scoring for all competing organizations.
- **Recommended Fix**: Introduce a platform-admin claim/scope separate from tenant RBAC for global model promotion, or store per-organization active model version overrides in `organizations.settings_json`.

#### F-02 [P0]: RBAC Privilege Escalation (`admin` -> `owner`) & Cross-Tenant User Co-option / Enumeration
- **Component**: Backend IAM / Organization Membership
- **Files**: `backend/app/api/v1/organizations.py:114-156`, `backend/app/schemas/common.py:37-41`
- **Reproduction**:
  1. Log in as an organization `admin` (who has `Permission.MEMBERS_MANAGE`) and `POST /api/v1/organizations/members` with `role="owner"`.
  2. Submit an existing user's email belonging to another tenant (Org B).
- **Actual Behavior**: (1) `admin` succeeds in creating/assigning `role="owner"` without any owner-only check. (2) When `email` matches an existing `User` in Org B (`organizations.py:121`), `add_member` silently attaches that user to Org A without their consent and returns that user's private `full_name` in `MemberOut` (cross-tenant PII disclosure & account co-option). (3) `MemberInviteRequest.email` uses plain `str` rather than `EmailStr`.
- **Expected Behavior**: Only `owner` may assign `owner`; adding an existing user must use a verified invitation token flow without leaking existing user attributes; email must be validated with `EmailStr`.
- **Root Cause**: Missing role-hierarchy check and direct user lookup/attachment without invitation acceptance.
- **Impact**: Horizontal/vertical privilege escalation and cross-tenant user enumeration.
- **Recommended Fix**: Move member management into an `OrganizationService`, forbid assigning roles higher than actor's role (only `owner` can grant `owner`), validate with `EmailStr`, and implement token-based email invitations.

#### F-03 [P0]: Severe ML Data Leakage (92.5% Candidate Overlap + Test-Set Tokenizer Fit + Circular Synthetic Labels) & Premature `production` Promotion
- **Component**: ML Data Pipeline, Training & Governance
- **Files**: `ml/datasets/synthetic.py:110-124,185-232`, `ml/datasets/validation.py:99-103`, `ml/training/train.py:187-190`, `configs/*.yaml:3-4`
- **Reproduction**: Run read-only split overlap check on `data/processed/synthetic_v1/pairs.csv` and inspect `ml/training/train.py:187-190`.
- **Actual Behavior**:
  1. **`222/240` (`92.5%`) of test pairs** and **`193/208` (`92.8%`) of validation pairs** contain `candidate_id`s already seen in training (`162` of `173` unique test candidates appear in train).
  2. `TalentTokenizer.train_from_texts(all_texts, ...)` fits the WordPiece vocabulary on **all** candidates and jobs across `train`, `val`, and `test`.
  3. `validation.py:99-103` checks only `job_id` leakage, giving false assurance of leak-free evaluation.
  4. Synthetic labels are generated by a 6-feature linear rubric (`synthetic.py:213-221`) whose exact 6 features are fed directly into Model B, and Model C targets are deterministic boolean combinations of its own inputs.
  5. All 4 synthetic-only models are automatically promoted to `"stage": "production"` via `configs/*.yaml` (`promote_to_production: true`).
- **Expected Behavior**: Disjoint evaluation splits testing unseen candidates AND unseen jobs; tokenizer fitted strictly on `train`; synthetic models restricted to `experimental`/`development` stage.
- **Root Cause**: Splitting solely along `job_id` while sampling candidates globally from the same pool, fitting tokenizer before splitting, and auto-promoting synthetic configs.
- **Impact**: Reported test metrics (`ROC-AUC=0.9788`, `NDCG@5=0.9967`) severely overstate out-of-sample generalization and create dangerous false confidence if promoted to production.
- **Recommended Fix**: Partition both `candidate_id` and `job_id` into disjoint train/val/test blocks (and separately measure warm-candidate vs cold-candidate splits), fit tokenizer strictly on `train` texts, and enforce a governance gate blocking `data_origin == "synthetic"` from `stage == "production"`.

---

### P1 — High Severity Blockers

#### F-04 [P1]: `Dockerfile.backend` and `Dockerfile.gpu` Cannot Build + Broken Compose Healthchecks
- **Component**: Infrastructure / Docker / CI
- **Files**: `infrastructure/docker/Dockerfile.backend:14-21`, `infrastructure/docker/Dockerfile.gpu:3,10,18-26`, `pyproject.toml:9`, `docker-compose.yml:62-120`, `.github/workflows/ci.yml:61`
- **Actual Behavior**:
  1. `pyproject.toml:9` declares `readme = "README.md"`, but neither `Dockerfile.backend` nor `Dockerfile.gpu` copies `README.md` before `pip install .` -> build fails with `FileNotFoundError: 'README.md'`.
  2. `Dockerfile.gpu:3,10` runs `apt-get install python3.12` on `nvidia/cuda:12.4.1-runtime-ubuntu22.04`, whose default Ubuntu 22.04 apt repos do not contain `python3.12`.
  3. `docker-compose.yml` reuses `Dockerfile.backend` (which embeds `HEALTHCHECK ... http://127.0.0.1:8000/health`) for `celery-worker`, `ml-inference` (port 8001), and `mlflow` (port 5000), marking all three containers permanently `unhealthy`.
  4. `docker-compose.yml` publishes Postgres, Redis, Backend, ML Inference, MLflow, Prometheus, and Grafana directly on `0.0.0.0` with hardcoded weak defaults and no isolated Docker networks.
- **Recommended Fix**: Copy `README.md` in both Dockerfiles; switch `Dockerfile.gpu` base image to Ubuntu 24.04 CUDA (`nvidia/cuda:12.4.1-runtime-ubuntu24.04`) or add deadsnakes PPA; define per-service `healthcheck:` overrides in `docker-compose.yml`; bind internal services to a private Docker network and expose only Nginx.

#### F-05 [P1]: Database Concurrency Race Conditions (Refresh Rotation, Idempotency, Optimistic Locking, Registration)
- **Component**: Backend Database & Transaction Safety
- **Files**: `backend/app/services/auth_service.py:72-80,153-204`, `backend/app/api/v1/matching.py:66-103`, `backend/app/services/talent_service.py:148-153,421-425`, `backend/alembic/versions/0001_initial_schema.py:21-29`
- **Actual Behavior**:
  1. `AuthService.refresh()` reads `RefreshToken` without `SELECT ... FOR UPDATE` or atomic `UPDATE ... WHERE revoked_at IS NULL`; two concurrent refreshes with the same token under PostgreSQL `READ COMMITTED` both succeed.
  2. `matching.py` checks `IdempotencyKey` before `score_single_match()` commits and inserts the key in a **second separate transaction**, allowing concurrent duplicate matching runs and `500 IntegrityError`.
  3. `CandidateService.update()` / `JobService.update()` check `expected_version` in Python without atomic `WHERE version = :expected` SQL updates, permitting lost updates.
  4. `0001_initial_schema.py` invokes `Base.metadata.create_all()` instead of frozen `op.create_table(...)` DDL, breaking forward migration immutability whenever ORM models evolve.
- **Recommended Fix**: Use `SELECT ... FOR UPDATE` or conditional `UPDATE ... RETURNING` for refresh tokens and optimistic version increments; perform idempotency key reservation atomically via `INSERT ... ON CONFLICT DO NOTHING`; replace `0001_initial_schema.py` with explicit frozen Alembic DDL and verify against live PostgreSQL 16.

#### F-06 [P1]: FastAPI Worker Hang on Redis Outage + Non-Idempotent Celery Task Retries + Unisolated Tests
- **Component**: Background Workers & Reliability
- **Files**: `backend/app/workers/celery_app.py:12-30`, `backend/app/workers/tasks.py:42-130`, `backend/app/core/config.py:59`, `backend/tests/conftest.py:118`
- **Reproduction**: With `.env` present (`CELERY_TASK_ALWAYS_EAGER=false`) and Redis not running, run `pytest backend/tests/test_talent_ml_concurrency_idempotency.py`.
- **Actual Behavior**: `POST /api/v1/matching/batch` (`async_execution=true`) **hung indefinitely** (>180 s) inside `run_batch_matching_task.delay()` because Kombu retries Redis broker connection without a timeout. Additionally, under `task_acks_late=True`, any worker crash/retry re-executes `run_batch_matching_task` without checking `req_row.status == "completed"` and inserts duplicate `MatchingResult` rows (no unique constraint on `(matching_request_id, candidate_id)`). Also `config.py:59` defaults `celery_task_always_eager = True`, risking synchronous blocking in production if the env var is omitted.
- **Recommended Fix**: Configure `broker_connection_retry=False` / `broker_transport_options={"socket_connect_timeout": 2, "socket_timeout": 2}` and fail fast with `503`; add unique constraint on `(matching_request_id, candidate_id)` and early-exit guard on completed requests; default `celery_task_always_eager = False`; set `celery_app.conf.task_always_eager = True` inside `conftest.py`.

#### F-07 [P1]: Frontend Concurrent 401 Refresh Token Stampede Triggers Forced Session Revocation
- **Component**: Frontend Auth Integration
- **Files**: `frontend/src/api/client.ts:32-49,68-73`
- **Actual Behavior**: `tryRefreshToken()` has no in-flight promise deduplication. When pages issuing parallel queries (`OverviewPage`, `MonitoringPage`, `SettingsPage`, `MatchingPage`) hit `401` simultaneously on JWT expiry, multiple concurrent `POST /api/v1/auth/refresh` calls send the **same** single-use refresh token. The second request trips backend reuse detection (`auth_service.py:161-175`), revoking the entire session family and logging the user out.
- **Recommended Fix**: Deduplicate concurrent refreshes behind a single module-level `refreshPromise: Promise<boolean> | null` mutex.

#### F-08 [P1]: Model B Training-Serving Feature Skew (`sim_mae=0.4977`, `conf_mae=0.3684`)
- **Component**: ML Training / Inference Consistency
- **Files**: `ml/training/train.py:423-444`, `ml/inference/engine.py:546-570`
- **Actual Behavior**: Model B is trained using a multi-hot skill cosine proxy (`sim_proxy`, `0.5*(sim_proxy+1)`) for features 0 and 1, whereas online serving feeds Model A's actual Dual-Encoder similarity and Platt calibrated confidence. Independent measurement on the test split showed `sim_mae = 0.4977` and `conf_mae = 0.3684` (causing test NDCG@5 to shift from `0.9967` to `0.9956`, and MAP from `1.0000` to `0.9956`).
- **Recommended Fix**: Generate out-of-fold Model A predictions on train/val/test and train Model B strictly on the exact feature distribution served in production.

#### F-09 [P1]: MLflow Tracking Silently Fails for Models B, C, and D (`WinError 161`)
- **Component**: MLOps Experiment Tracking
- **Files**: `ml/training/utils.py:155-185`
- **Reproduction**: Run two sequential `MLflowTracker.start_run()` calls in one process on Windows with default `MLFLOW_TRACKING_URI` unset (reproduced in isolated temp dir).
- **Actual Behavior**: Run 1 (`matching`) calls `mlflow.set_tracking_uri("file:///D:/.../mlruns")`, which mutates `os.environ["MLFLOW_TRACKING_URI"]`. Run 2 (`ranking`) reads that `file:///D:/...` value and runs `Path(uri.removeprefix("file:")).resolve().mkdir(...)` -> invalid Windows path `\\\D:\...` -> raises `FileNotFoundError: [WinError 161]`. Lines `182-184` catch `except Exception:` and silently disable MLflow (`mlflow_run_id = None`) without logging a single warning.
- **Recommended Fix**: Parse file URIs using `urllib.parse.urlparse` + `urllib.request.url2pathname`, never swallow tracking exceptions silently (log warnings or fail in strict mode), and add unit tests covering sequential multi-experiment MLflow runs.

#### F-10 [P1]: Unwired `INFERENCE_MODE=remote` & Unauthenticated Standalone Inference Server (`:8001`)
- **Component**: Architecture / Security
- **Files**: `backend/app/core/config.py:64-65`, `ml/inference/server.py:1-130`, `docker-compose.yml:95-106`
- **Actual Behavior**: `backend/app/` contains zero code calling `INFERENCE_SERVICE_URL` when `INFERENCE_MODE=remote`. Meanwhile `ml/inference/server.py` exposes `/v1/match/batch`, `/v1/rank`, `/v1/skill-gaps`, `/v1/career-path` with **zero authentication**, and `docker-compose.yml` publishes `8001:8001` directly to the host.
- **Recommended Fix**: Implement an authenticated `RemoteInferenceClient` in backend when `INFERENCE_MODE=remote`, require an internal bearer/mTLS token on `ml/inference/server.py`, and remove host port publishing `8001:8001`.

#### F-11 [P1]: Stubbed Malware Scanner, DOCX ZIP-Bomb Vulnerability, Broken Compressed PDF Parsing & Incomplete PII Anonymization
- **Component**: Security / Document Processing / Privacy
- **Files**: `backend/app/core/security.py:213-222`, `ml/preprocessing/resume_parser.py:27-49`, `backend/app/services/talent_service.py:242-270`
- **Actual Behavior**:
  1. `MalwareScanner` only checks EICAR and `MZ`/`\x7fELF` byte prefixes — not an enterprise AV scanner.
  2. `extract_text_from_bytes()` reads `word/document.xml` from untrusted `.docx` ZIP archives with **no uncompressed size limit** (ZIP-bomb DoS vector).
  3. PDF extraction runs regex on raw `latin-1` bytes, failing on standard compressed FlateDecode PDFs.
  4. `anonymize_or_delete(hard_delete=False)` leaves `summary`, `location`, `experiences`, `education`, `parsed_metadata_json`, and `MatchingResult.explanation_json` unredacted.
- **Recommended Fix**: Integrate `clamd`/ICAP scanner; enforce `zipinfo.file_size` cap before reading `.docx` XML; replace regex PDF reader with `pypdf` under timeout/memory bounds; scrub all candidate text/relational fields on anonymization.

#### F-12 [P1]: `CrossAttentionMatcher` Receives Zero Gradients & Is Bypassed During Serving
- **Component**: PyTorch Model A
- **Files**: `ml/models/matching.py:231-287`, `ml/training/train.py:282-287`, `ml/inference/engine.py:487-490`, `ml/tests/test_models.py:22-56`
- **Actual Behavior**: `InfoNCELoss` only receives `(candidate_embedding, job_embedding)` and ignores `similarity_score` (where `cross_attention` is blended). Forensic test confirmed `CrossAttentionMatcher params with non-zero grad under InfoNCELoss: 0/14`. `test_matching_model_shapes_and_gradients` passed only because its weak assertion (`grad_count > 10`) did not verify that `cross_attention` parameters received gradients! Moreover, `InferenceEngine.batch_match()` multiplies cached embeddings directly (`np.matmul`), never calling `cross_attention`.
- **Recommended Fix**: Pass `out["similarity_score"]` into the BCE/contrastive loss when `use_cross_attention=True` and add a cross-attention inference path (or remove the unimplemented flag).

---

### P2 — Medium Severity Findings

- **F-13 [P2]: Registry `manifest.json` vs `registry_index.json` Stage Desync & Dirty-Tree `git_revision`** (`ml/registry/store.py:139-149`): `promote_to_production()` updates `registry_index.json` only, leaving `models_store/*/v1/manifest.json` permanently showing `"stage": "staging"`. Also registered artifacts carry `git_revision: "0b74fc8"` (pre-commit dirty tree). No explicit rollback endpoint exists.
- **F-14 [P2]: Rate Limiter Broken Behind Nginx & Unbounded Memory Growth** (`backend/app/main.py:98-102`, `backend/app/core/security.py:187-210`): Keys on `request.client.host` (Nginx container IP for all users behind reverse proxy), is process-local across `--workers 4`, and never evicts empty buckets from `_buckets`.
- **F-15 [P2]: Live Drift Monitoring Missing Feature/Embedding Drift & False-Positive PSI on Small Samples** (`backend/app/services/mlops_service.py:85-95`, `ml/monitoring/drift.py:46-66`): `mlops_service.py` never passes features or embeddings to `run_drift_analysis()`, accesses private `self.engine._loaded`, and computes 10-bin PSI with `n >= 2` samples (guaranteed false-positive `critical` alerts).
- **F-16 [P2]: 5 Declared Prometheus Metrics Never Instrumented + 2 Dead ORM Tables** (`backend/app/core/telemetry.py:25-78`, `backend/app/models/__init__.py:417-460`): `DB_QUERY_LATENCY_SECONDS`, `REDIS_LATENCY_SECONDS`, `CELERY_QUEUE_DEPTH`, `ML_DATA_QUALITY_FAILURES_TOTAL`, `ML_GPU_MEMORY_USED_BYTES` have zero call sites; `TrainingRun` and `ModelVersion` tables are never written or queried.
- **F-17 [P2]: Benchmark Methodology Flaws** (`scripts/benchmark_inference.py:33,108-115,134-190`): `ranking_32_candidates` ran on 100% cached embeddings (cache not cleared); `api_matching_score_4_threads` tested 1 cached pair over ASGI `TestClient` + SQLite; `throughput_rps` computed `1000/mean_ms` instead of concurrent wall-clock throughput.
- **F-18 [P2]: Taxonomy Provenance & CC BY 4.0 Attribution Gap** (`data/taxonomy/talent_taxonomy.json`): Skill/occupation IDs (`ESCO-SK-PY`, `ONET-15-2051-ML`) are custom synthetic identifiers rather than official ESCO v1.1 URIs or O*NET 28.x SOC records, and all 134 transfer edges are manually authored heuristics.
- **F-19 [P2]: Frontend RBAC & Synthetic-Data Banner Gaps + Thin Test Coverage** (`frontend/src/pages/*.tsx`, `frontend/src/__tests__/App.test.tsx`): Only 2/14 pages (`ModelVersionsPage`, `SettingsPage`) check `hasPermission` (viewers see mutating buttons that fail with 403); `MatchingPage`/`RankingPage`/`SkillGapPage`/`CareerPathPage` omit synthetic-model warning banners; only 3 unit tests cover the entire 14-page frontend; `0%` test coverage on `ml/inference/server.py`, `ml/training/evaluate.py`, and `ml/training/export.py`.

---

### P3 — Low Severity Findings

- **F-20 [P3]: Metric Tie-Handling & Empty-Positive Group Edge Cases** (`ml/evaluation/metrics.py:27,98-115`): Unstable `np.argsort` without tie-averaging; empty-positive groups contribute `0.0` to macro MRR/MAP/Recall.
- **F-21 [P3]: Incomplete Checkpoint Recovery & Determinism** (`ml/training/train.py:239-245`, `ml/training/utils.py:25-33`): Resume only implemented for Model A and does not restore LR scheduler, AMP `GradScaler`, or early-stopping counter; `DataLoader` lacks seeded `generator`/`worker_init_fn`.
- **F-22 [P3]: API Timing Oracle on Login & Public `/docs` in Nginx** (`backend/app/services/auth_service.py:117-120`, `infrastructure/nginx/nginx.conf:53-59`): Non-existent emails skip Argon2id verification; Nginx exposes `/docs` and `/openapi.json` unconditionally and sets deprecated `X-XSS-Protection` without `Content-Security-Policy` or `HSTS`.
- **F-23 [P3]: Multi-Worker Production RAM Multiplication & Frontend Bundle Splitting** (`docker-compose.prod.yml:15-17`, `frontend/dist/assets/index-D0jk17HK.js`): `--workers 4` loads 4 copies of all PyTorch models into API RAM; 676.9 kB JS chunk lacks `React.lazy()` route splitting.

---

## 5. PyTorch and ML Audit

- **Model A (`ml/models/matching.py`)**: 2-layer pre-LayerNorm `nn.TransformerEncoder` (`d_model=128, nhead=4, dim_feedforward=256, enable_nested_tensor=False`), masked attention pooling with all-masked row protection, separate candidate (`67-d`) and job (`130-d`) structured MLPs, L2-normalized `128-d` projections, learnable clamped temperature (`[0.02, 1.0]`, final `0.0712`), and validation-fit monotonic `PlattCalibrationHead` (`softplus(scale)=10.0725, bias=-0.0991`). **Defects**: `CrossAttentionMatcher` gets `0/14` gradients under `InfoNCELoss` and is skipped at inference; `backbone_type` is unused; tokenizer fitted on all splits.
- **Model B (`ml/models/ranking.py`)**: `CandidateRankerNet` residual-gated MLP (`[64, 32]`) with valid Pointwise (MSE), Pairwise (RankNet `softplus`), and Listwise (ListNet softmax cross-entropy) losses and masked padding. Feature attributions (`grads * feat`) are mathematically valid input-×-gradient attributions. **Defects**: Trained on skill cosine proxy instead of Model A outputs (`sim_mae=0.4977`, `conf_mae=0.3684`); circular synthetic rubric features explain why GBDT (`0.9989`) slightly beats PyTorch (`0.9967`) — trees excel at low-dimensional axis-aligned synthetic formulas.
- **Model C (`ml/models/skill_gap.py`)**: 3-head MLP (`gap_head`, `importance_head`, `transfer_head`). **Defects**: Gap target is an exact boolean function of its own inputs (`(req | pref) & ~cand`), yet achieves only `0.8264` Micro-F1; online serving (`engine.py:648-680`) ignores neural gap probabilities for set membership and hard-masks transferability to taxonomy graph lookups. Unknown skills not in taxonomy receive fallback importance `0.95`/`0.55` and zero transferability.
- **Model D (`ml/models/career_path.py`)**: Role embedding (`num_roles + 1` unknown bucket), education embedding, skills multi-hot, numeric `[years, history_len]`, multi-label `BCEWithLogitsLoss`. Consistently enforces `is_hiring_probability: False` and explicit disclaimer.
- **Training & Serving**: `torch.inference_mode()`, CUDA AMP autocast, warmup, SHA-256 verification, timeout executor, and bounded LRU+TTL cache are genuinely implemented in `ml/inference/engine.py`. Checkpoint recovery is partial (Model A only; omits scheduler/scaler state).

---

## 6. Data and Evaluation Integrity

Independent read-only forensics on `data/processed/synthetic_v1/`:
- **Split Partitioning**:
  - `job_id`: `train=62, val=13, test=15` — **0** cross-split overlap (`tr&va=0, tr&te=0, va&te=0`).
  - `candidate_id`: `train=305, val=154, test=173` — **`tr&te=162`, `tr&va=143` -> `222/240` (`92.5%`) of test pairs and `193/208` (`92.8%`) of val pairs leak training candidates**.
  - Duplicate `(candidate_id, job_id)` pairs: `0`. Duplicate job descriptions: `4` (template collisions). Empty-positive test job groups: `0` (min `4`, max `7`, mean `5.40` positives per test job).
  - `career_transitions`: `train=224, val=48, test=48`, `0` exact `(role, skills)` overlaps.
- **Independent Metric Reproduction** (loaded directly from `models_store/*/v1/model.pt`, verified SHA-256 = `True` for all 4):
  - Model A: `roc_auc=0.9788`, `pr_auc=0.9442`, `f1=0.9455`, `accuracy=0.9625`, `brier_score=0.0402`, `ece=0.0463`, `ndcg@5=0.9415`, `ndcg@10=0.9342` — **exact 4-decimal match**.
  - Model B (training proxy features): `ndcg@5=0.9967`, `ndcg@10=0.9957`, `mrr=1.0`, `map=1.0` — **exact match**.
  - Model B (actual Model A inference features): `ndcg@5=0.9956`, `ndcg@10=0.9937`, `map=0.9956` (confirms feature skew).
  - Model C: `micro_f1=0.8264`, `mean_ap=0.8925`, `recall_at_5=0.683` — **exact match**.
  - Model D: `micro_f1=0.9608`, `mean_ap=0.9372`, `recall_at_3=0.8983`, `recall_at_5=0.9865` — **exact match**.
- **Generalization Assessment**: Unseen-candidate generalization, unseen-skill generalization, temporal drift, and real-world resume linguistic variance are **completely unvalidated**.

---

## 7. Backend and Security Audit

- **Verified Controls**: Argon2id hashing, JWT validation with required claims, tenant filtering on `CandidateRepository`/`JobRepository`/`MatchingRepository`, EICAR/magic-byte rejection, regex prompt-injection filtering, PII log redaction, HTTP security headers, production placeholder-secret startup check (`config.py:92-102`).
- **Confirmed Vulnerabilities**:
  - **P0**: Cross-tenant global model promotion (F-01); `admin` -> `owner` escalation & cross-tenant user co-option/enumeration (F-02).
  - **P1**: Unauthenticated `ml/inference/server.py:8001` published in Compose (F-10); DOCX ZIP-bomb DoS (F-11); stubbed AV scanner & incomplete PII anonymization (F-11); Redis outage HTTP worker hang (F-06); concurrent refresh/idempotency/optimistic-lock races (F-05).
  - **P2/P3**: Rate limiter behind Nginx & memory leak (F-14); login timing oracle & unauthenticated `/docs` + `/metrics` (F-22).
- **Previously Documented Residual Issues Classification**:
  1. In-process `SlidingWindowRateLimiter` -> **Deployment Blocker** for multi-worker/multi-replica behind Nginx.
  2. Missing live ClamAV/ICAP integration -> **Deployment Blocker** for untrusted public resume uploads.
  3. TLS/HSTS termination -> **Mandatory Infrastructure Prerequisite** before any external traffic.
  4. Secret manager integration -> **Mandatory Infrastructure Prerequisite** before staging/production.

---

## 8. MLOps and Infrastructure

- **MLflow**: Root cause of `mlflow_run_id: null` on Models B, C, D confirmed as `WinError 161` from `Path(uri.removeprefix("file:"))` on MLflow's mutated `file:///...` env var, hidden by silent `except Exception:` (F-09).
- **Model Governance**: All 4 synthetic models are tagged `"production"` in `registry_index.json` while `manifest.json` says `"staging"` (F-13). Recommend strict lifecycle stages: `experimental` (synthetic/smoke) -> `validated` (real-data offline + fairness audited) -> `staging` (shadow/canary) -> `production` (approved & rollback-capable).
- **Docker / Compose / CI**: Both backend and GPU Dockerfiles fail build due to missing `README.md` (`pyproject.toml:9`); GPU Dockerfile requests nonexistent `python3.12` on `ubuntu22.04`; Compose healthchecks break on `celery-worker`, `ml-inference`, and `mlflow`; Compose exposes internal ports on `0.0.0.0` without network isolation; CI lacks PostgreSQL service and security scanning.
- **CUDA / GTX 1650 (4 GB VRAM)**: Compact model footprints (~6.6 MB matching checkpoint, +11 MB RSS) easily fit within 4 GB VRAM for inference and batch-32 training, **but** CUDA runtime and `Dockerfile.gpu` remain unverified.

---

## 9. Performance and Reliability

- **Hardware**: Windows 11, 12-core Intel CPU, `torch 2.16.0+cpu` (`CUDA=False`), 14.94 GB free on `D:`.
- **Benchmark Critique (`artifacts/benchmark_results.json`)**:
  - Cold start (`1,864.5 ms`), single uncached match (`P50=12.97 ms, P95=116.81 ms`), single cached match (`P50=1.32 ms`), and batch-32 uncached (`P50=26.75 ms`) are reproducible microbenchmarks on CPU.
  - **Invalidated claims**: `ranking_32_candidates` (`P50=6.31 ms`) ran on 100% cached embeddings; `api_matching_score_4_threads` (`P50=70.06 ms, 0 errors/40`) hit 1 cached pair over ASGI `TestClient` + SQLite and reported single-thread reciprocal RPS (`1000/80.246 = 12.46`) rather than true 4-thread aggregate throughput. These numbers do **not** represent production multi-tenant HTTP + PostgreSQL + Redis capacity.
- **Failure Behavior**: Redis downtime hangs async batch HTTP handlers indefinitely (F-06); Celery worker crash mid-task leaves `MatchingRequest` stuck in `running` or duplicates results on retry (F-06).

---

## 10. Test Results (Independently Executed)

| Suite / Tool | Command Executed | Observed Result | Notes |
| :--- | :--- | :--- | :--- |
| **Pytest (default env)** | `pytest ml/tests backend/tests -v` | **HUNG (>180 s)** on `test_talent_ml_concurrency_idempotency.py` | Local `.env` had `CELERY_TASK_ALWAYS_EAGER=false`; `conftest.py` failed to override `celery_app.conf.task_always_eager` (F-06). |
| **Pytest (isolated eager env + coverage)** | `$env:CELERY_TASK_ALWAYS_EAGER='true'; pytest ml/tests backend/tests -v --cov=backend/app --cov=ml --cov-report=term` | **22 passed, 0 failed, 1 skipped** in 34.91 s · **88% total coverage** (4,776 stmts, 572 missed) | Skipped: `ml/tests/test_models.py:149` (`test_gpu_compatibility`, no CUDA runtime). |
| **Ruff** | `ruff check backend ml scripts` | **0 errors** (`All checks passed!`) | Verified cleanly. |
| **Mypy** | `mypy backend/app ml` | **0 errors** (`Success: no issues found in 72 source files`) | Verified cleanly. |
| **Frontend Lint & Tests** | `cd frontend; npm run lint; npm test` | **tsc 0 errors**, **Vitest 3/3 passed** (8.86 s) | Only 1 test file covering 3 cases across 14 pages. |

**Critical Coverage Gaps**:
- `0%` coverage: `ml/inference/server.py`, `ml/training/evaluate.py`, `ml/training/export.py`.
- Untested production paths: real PostgreSQL transactions/locks, real Redis + Celery broker, concurrent refresh/idempotency/optimistic-lock races, PDF/DOCX extraction, `PublicCSVDatasetAdapter`, OpenTelemetry export, `MLflowTracker` multi-run tracking, and 13 of 14 frontend pages.

---

## 11. Production Blockers (Prioritized with Acceptance Criteria)

| Priority | Blocker ID | Required Fix | Independent Acceptance Criteria |
| :-: | :-: | :--- | :--- |
| 1 | **F-01 (P0)** | Isolate or super-admin-gate model promotion | Non-platform tenant `owner` gets `403` on global `POST /api/v1/ml/models/promote`; verified by cross-tenant test. |
| 2 | **F-02 (P0)** | Enforce RBAC role hierarchy & invite consent in `add_member` | `admin` assigning `owner` returns `403`; adding existing other-tenant email does not return their name or attach them without token consent. |
| 3 | **F-03 (P0)** | Eliminate candidate & tokenizer leakage; block synthetic models from `production` | `candidate_id` & `job_id` test overlap = `0%`; tokenizer fitted on `train` only; `ModelRegistry.promote_to_production()` rejects `data_origin == "synthetic"`. |
| 4 | **F-04 (P1)** | Fix `Dockerfile.backend`, `Dockerfile.gpu`, Compose healthchecks & networks | `docker build` passes for backend, GPU, and frontend images; `docker compose up -d` reaches `healthy` on every service with only Nginx published externally. |
| 5 | **F-05 (P1)** | Fix DB concurrency races & freeze Alembic DDL | Concurrent PostgreSQL 16 tests prove: 2 simultaneous refreshes yield exactly 1 success + 1 failure; 2 simultaneous same-key idempotency calls create exactly 1 `MatchingResult`; 2 concurrent PATCHes with same `expected_version` yield 1 `200` + 1 `409`. |
| 6 | **F-06 (P1)** | Fail-fast Celery broker timeouts, task idempotency & test isolation | Stopping Redis causes `async_execution=true` to return `503` in <3 s; retrying same task creates 0 duplicate `MatchingResult` rows; `pytest` passes with `.env` present. |
| 7 | **F-07 (P1)** | Deduplicate frontend 401 refresh calls | 5 simultaneous 401 requests trigger exactly 1 `POST /api/v1/auth/refresh` and all 5 retry with the new JWT. |
| 8 | **F-08 (P1)** | Eliminate Model B training-serving feature skew | Model B trained on out-of-fold Model A predictions; `sim_mae == 0.0` between train and serving pipelines. |
| 9 | **F-09 (P1)** | Fix `MLflowTracker` Windows/POSIX URI parsing & remove silent swallowing | `scripts/train_all.py` records non-null `mlflow_run_id` for all 4 models with artifacts logged in MLflow. |
| 10 | **F-10 (P1)** | Wire `INFERENCE_MODE=remote` & authenticate `:8001` | Unauthenticated request to `:8001` returns `401`; backend with `INFERENCE_MODE=remote` successfully routes inference to `:8001`. |
| 11 | **F-11 (P1)** | Production document security & full PII anonymization | Live `clamd` integration test passes; ZIP-bomb `.docx` rejected; compressed PDF parsed accurately; anonymized candidate contains zero PII across all tables. |
| 12 | **F-12 (P1)** | Fix `CrossAttentionMatcher` training/inference or remove dead option | When `use_cross_attention=True`, all `14/14` params receive non-zero gradients and inference uses cross-attention. |

---

## 12. Recommended Remediation Roadmap

- **Phase A — Critical Security & Correctness (Week 1)**: Resolve F-01, F-02, F-07, F-10, F-11, F-14; add security regression tests and CI `bandit`/`pip-audit`/`npm audit` checks.
- **Phase B — Database, Concurrency & Infrastructure Verification (Week 2)**: Resolve F-04, F-05, F-06; freeze Alembic DDL; run full concurrency, Celery crash-recovery, and Docker Compose integration suites against live PostgreSQL 16 + Redis 7.
- **Phase C — ML Data Integrity & Real-World Validation (Weeks 3–4)**: Resolve F-03, F-08, F-09, F-12, F-13, F-15, F-18; ingest official ESCO/O*NET + licensed real/partner talent data; retrain with disjoint candidate+job splits; conduct demographic fairness & calibration audit before allowing `production` promotion.
- **Phase D — Reliability, Observability & Performance (Week 5)**: Instrument the 5 missing Prometheus metrics (F-16); verify OTel export; fix benchmark methodology (F-17) and run sustained Locust load tests against multi-worker staging + PostgreSQL + GPU inference; expand frontend tests and route code-splitting (F-19, F-23).
- **Phase E — Production Deployment Approval**: Re-run independent audit sign-off against the Verified Deployment Checklist below.

---

## 13. Verified Deployment Checklist

- [ ] All P0 and P1 blockers (F-01 through F-12) closed with automated regression tests.
- [ ] Zero cross-tenant access verified across all API endpoints including MLOps and organization membership.
- [ ] `docker build` passes for `Dockerfile.backend`, `Dockerfile.frontend`, and `Dockerfile.gpu`.
- [ ] Full `docker compose -f docker-compose.yml -f docker-compose.prod.yml up` verified healthy against live PostgreSQL 16 and Redis 7.
- [ ] Concurrent PostgreSQL tests pass for refresh rotation, idempotency, optimistic locking, and Celery retry safety.
- [ ] Models trained on non-synthetic, leak-free (disjoint candidate + job) data with documented fairness audit and non-null MLflow lineage.
- [ ] Live TLS/HSTS termination, external secret manager, Redis-backed rate limiting, and `clamd`/ICAP malware scanning operational.
- [ ] Staging Locust load test meets defined P95/P99 latency and error-rate SLOs.
- [ ] Prometheus alerts and Grafana dashboards verified receiving live metrics (including DB, Redis, Celery, GPU, and drift).

---

## 14. Final Engineering Recommendation

**Block production deployment.** Restrict the current codebase to **local development and internal technical demonstrations only**. Proceed with Phase A and Phase B remediations immediately before deploying to a shared staging environment, and complete Phase C (leak-free real-world evaluation and fairness validation) before exposing any ML recommendations to external recruiters or candidates.
