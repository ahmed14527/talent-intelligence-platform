# Full Linux Staging Verification Report
## Talent Intelligence Platform — End-to-End Infrastructure, Security, Reliability & Production Readiness Audit

**Date:** 2026-12-28 (Updated Post-Remediation Pass)  
**Git Base Revision:** `9ee256b` (`main`, post-remediation working tree verified locally & in isolated Linux staging containers)  
**Machine-Readable Evidence Directory:** `artifacts/staging_verification/` (`01..15` baseline audit; `16..21` post-remediation verification)  
**Live Status Tracker:** `docs/LINUX_STAGING_STATUS.md`  

---

## 1. Executive Summary

An isolated 12-container Linux staging deployment (`-p tip-staging`) of the Talent Intelligence Platform was launched, operated, stress-tested, fault-injected, remediated, and re-verified end-to-end on Docker Desktop's Linux Engine (`Linux 6.6.87.2-microsoft-standard-WSL2 x86_64`) backed by an Ubuntu 24.04.3 LTS WSL2 guest and an NVIDIA GeForce GTX 1650 GPU.

Following the initial audit pass (`artifacts/staging_verification/01..15`), all six locally reproducible staging defects and verification gaps (**`STG-BUG-01`**, **`STG-SEC-01`**, **`STG-BUG-03`**, **`STG-BUG-02`**, **`STG-SEC-02`**, and **Real Chromium Playwright Multi-Tab Authentication**) were fixed at root cause, unit-tested, rebuilt into Linux Docker images, and re-verified live against the running staging stack (`artifacts/staging_verification/16..21`).

- **Overall Linux Staging Verdict:** **`LINUX STAGING PARTIALLY VERIFIED`** *(6/6 locally verifiable staging remediation items are `FIXED_AND_VERIFIED`; external public TLS 1.3 + HSTS + managed secrets vault **`STG-SEC-03`** remains honestly **`NOT_VERIFIED`** because no public staging domain, external CA/ACME cert, or Vault/KMS secret provider exists on this local WSL2 workstation).*
- **Separate Production Readiness Verdict:** **`NOT READY FOR PRODUCTION`** *(all four registered ML models — `matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2` — remain synthetic-only `stage="experimental"` pending real-world hiring outcome validation and demographic fairness auditing, in addition to `STG-SEC-03`).*

### Post-Remediation Findings Matrix

| Finding | Severity | Status | Key Verification Evidence |
| :--- | :---: | :---: | :--- |
| **STG-BUG-01** — Ranking `ThreadPoolExecutor` Deadlock | P1 | **FIXED_AND_VERIFIED** | Baseline Locust (`8u/40s`): `575` reqs (+151%), **`0` failures (`0.0%`)**, `0/111` ranking failures, P95 `93 ms`, P99 `180 ms` (was `15,000 ms`), `0` duplicate DB rows (`18_stg_bug01_post_fix_locust.json`). |
| **STG-SEC-01** — Disable FastAPI Docs in Production | P1 | **FIXED_AND_VERIFIED** | `/docs`, `/redoc`, `/openapi.json` return HTTP `404` on both direct FastAPI (`18001`) and Nginx (`18080`) when `APP_ENV=production`; `200` preserved in `development` (`16_stg_sec01_sec02_live_nginx.json`). |
| **STG-BUG-03** — Celery Whole-Container `SIGKILL` Recovery | P1 | **FIXED_AND_VERIFIED** | Whole-container `docker kill -s SIGKILL` redelivered & completed in `23.25 s`, `10/10` DB rows, post-commit replay `idempotent_replay=True`, `0` duplicates, `0` unacked left in Redis (`17_stg_bug03_whole_container_sigkill.json`). |
| **STG-BUG-02** — Invalid CUDA Docker Base Image | P1 | **FIXED_AND_VERIFIED** | Built `tip-ml-gpu:verified` (`nvidia/cuda:12.6.3-runtime-ubuntu24.04`, `torch 2.14.1+cu126`, `5,288.21 MB`); live GTX 1650 `nvidia-smi`, `torch.cuda.is_available()=True`, `512x512` matmul `56.18 ms`, all 4 models on CUDA (`29.82 MB` VRAM), CPU fallback verified (`20_stg_bug02_gpu_cuda_verified.json`). |
| **STG-SEC-02** — Duplicate Security Headers | P2 | **FIXED_AND_VERIFIED** | Single non-duplicated headers (`X-Frame-Options`, `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, strict API/SPA `CSP`, no `X-XSS-Protection`) verified through Nginx on `200` (API & SPA), `302`, `401`, `403`, `404`, and `503` (`16_stg_sec01_sec02_live_nginx.json`). |
| **Playwright Multi-Tab Auth** — Real Chromium E2E | P1 | **FIXED_AND_VERIFIED** | Real Chromium 2-tab E2E caught & verified fix for staggered-401 race: exact `1` `/auth/refresh` (`200`), PG token rotation without family revocation, live `BroadcastChannel` account switch & logout propagation, zero infinite loops (`19_playwright_multitab_auth.json`). |
| **STG-SEC-03** — External TLS 1.3, HSTS & Managed Secrets | P2 | **NOT_VERIFIED** | Opt-in `ENABLE_HSTS` / `HSTS_MAX_AGE_SECONDS` implemented & unit-tested; live public TLS 1.3 / HSTS / Vault-KMS rotation cannot be verified on a local loopback workstation. |

---

## 2. Host Environment

Captured in `artifacts/staging_verification/01_preflight.json`:

| Property | Measured Value |
| :--- | :--- |
| **Linux Container Runtime / Guest** | Docker Desktop Linux Engine `29.4.2` (`OSType=linux`), WSL2 Ubuntu `24.04.3 LTS (Noble Numbat)` |
| **Linux Kernel / Arch** | `6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64` |
| **Host OS (Hypervisor)** | Microsoft Windows 11 Home (`10.0.26300`, 64-bit) — *local WSL2 Linux VM, not a public cloud staging host* |
| **CPU** | 12th Gen Intel Core i5-12450H (`8` physical cores / `12` logical CPUs exposed to Docker Linux) |
| **RAM (WSL2 / Docker Linux)** | `15.46 GiB` total + `4.0 GiB` swap (`31.68 GiB` host physical RAM) |
| **GPU & Driver** | `NVIDIA GeForce GTX 1650` (`4096 MiB` VRAM), Driver `581.83`, NVIDIA Container Toolkit passthrough active via `/dev/dxg` |
| **Docker / Compose** | Docker `29.4.2`, Docker Compose `v5.1.3`, root `/var/lib/docker` |
| **Python / Node** | Container Python `3.12.16` (Host `3.12.10`); Container Node `22-alpine` (Host Node `v24.15.0`, npm `11.12.1`) |

---

## 3. Docker Build Results (F-04 & STG-BUG-02)

Captured in `artifacts/staging_verification/02_docker_images_and_config.json`, `20_stg_bug02_gpu_cuda_verified.json`, and `21_post_remediation_regressions.json`:

| Image | Build Command | Exit Code | Image ID / Digest | Size | Runtime Checks | Status |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: |
| `tip-backend:latest` | `docker build -f infrastructure/docker/Dockerfile.backend -t tip-backend:latest .` | `0` | `sha256:2c487cf9cf0b...594` | `574.73 MB` | `python=3.12.16`, `torch=2.16.0+cpu`, `user=appuser (uid=999)`, `StopSignal=SIGTERM`, all app/ML imports clean | **FIXED_AND_VERIFIED** |
| `tip-frontend:latest` | `docker build -f infrastructure/docker/Dockerfile.frontend -t tip-frontend:latest .` | `0` | Built post-F-07 fix | `20.19 MB` | `nginx/1.27.5`, strict TS + Vite production bundle | **FIXED_AND_VERIFIED** |
| `clamav/clamav:stable` | Staging Compose | `0` | `sha256:46eb6eaa5c37...eddd` | `151.84 MB` | `ClamAV 1.5.5/28224`, `3,628,216` live CVD signatures | **FIXED_AND_VERIFIED** |
| `tip-ml-gpu:verified` (`STG-BUG-02`) | `docker build -f infrastructure/docker/Dockerfile.gpu -t tip-ml-gpu:verified .` | **`0`** | `sha256:6206a37d8833...08d` | `5,288.21 MB` | Base `nvidia/cuda:12.6.3-runtime-ubuntu24.04`, `torch=2.14.1+cu126`, `user=mluser (uid=999)`, `StopSignal=SIGTERM` | **FIXED_AND_VERIFIED** |

### Compose Config Validation
- `docker compose -f docker-compose.yml config --quiet`: **PASS (`exit 0`)**
- `docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet` (with ephemeral secrets): **PASS (`exit 0`)**
- `docker compose -f docker-compose.yml -f docker-compose.gpu.yml config --quiet`: **PASS (`exit 0`)**
- `docker compose --env-file nul -f docker-compose.yml -f docker-compose.prod.yml config --quiet` (missing secrets): **PASS fail-closed (`exit 1`)**

---

## 4. Compose Runtime Results

Captured in `artifacts/staging_verification/02_compose_runtime.json` and `15_regressions_security.json`:

- **Services Started & Healthy:** **12 / 12** (`postgres`, `redis`, `clamav`, `ml-inference`, `backend-1`, `backend-2`, `celery-worker`, `mlflow`, `frontend`, `nginx`, `prometheus`, `grafana`).
- **Internal Network Isolation:** `staging_internal` has `Internal=true`; zero host ports published on `postgres`, `redis`, `clamav`, `ml-inference`, `celery-worker`, `mlflow`, `frontend`, `prometheus`, or `grafana`. Zero `0.0.0.0` or `::` wildcard host bindings.
- **Graceful Restart & Persistence:** `docker restart tip-staging-backend-2-1` recovered `/ready` (`200 OK`) in `5.14 s`; PG16 and ClamAV volumes persisted across restarts.

---

## 5. PostgreSQL 16 Results (F-01, F-02, F-05)

Captured in `artifacts/staging_verification/03_postgres16.json`:

- **Schema & Migrations:** Live `PostgreSQL 16.16`, Alembic head `0003_f05_f06_concurrency` (no schema changes required by remediation), `21` tables, `59` UUID columns, `11` JSONB columns, `32` FKs. Disposable DB round-trip (`upgrade head -> downgrade base -> upgrade head`) exited `0`.
- **2-Replica Concurrency (`backend-1` vs. `backend-2`):**
  - Refresh token rotation: `[200, 401]` + subsequent winning-token use `401` (family revocation confirmed).
  - Optimistic locking (`expected_version=1`): `[200, 409]`, final `version=2`, zero lost updates.
  - Durable idempotency: `[200, 409]`, replay `200`, payload mismatch `409`, `1` `matching_requests` row and `1` `idempotency_keys` row.
- **F-01 & F-02 Live Regressions:** Tenant `owner` calling `POST /api/v1/ml/models/promote` rejected with `403`; cross-tenant candidate read rejected with `404`.

---

## 6. Redis 7 and Celery Whole-Container SIGKILL Recovery (F-06 & STG-BUG-03)

Captured in `artifacts/staging_verification/04_redis_celery_sigkill.json` (baseline) and `17_stg_bug03_whole_container_sigkill.json` (post-fix):

- **Root Cause (`STG-BUG-03`):** `backend/app/workers/celery_app.py` previously hardcoded `visibility_timeout = 3600` (1 hour) vs. `task_time_limit = 300`, and inherited Kombu's default Redis sweep settings (`unacked_restore_interval=10`, `unacked_restore_throttle=10`, creating a ~100-second blind sweep delay after worker restart).
- **Fix Implemented:**
  - `backend/app/core/config.py`: Added validated settings `celery_task_soft_time_limit_seconds` (default `120s`), `celery_task_time_limit_seconds` (default `150s`), and `celery_visibility_timeout_seconds` (default `180s`), enforcing `soft_time_limit < task_time_limit < visibility_timeout` so active tasks are never prematurely duplicated while whole-container crashes recover in bounded time.
  - `backend/app/workers/celery_app.py`: Configured `broker_transport_options["visibility_timeout"]`, `unacked_restore_interval = min(10, max(2, visibility_timeout // 4))`, and `unacked_restore_throttle = 1`.
- **Live Staging Verification (`17_stg_bug03_whole_container_sigkill.json`):**
  - Staging config: `soft=10s`, `hard=15s`, `visibility_timeout=20s`, `unacked_restore_interval=5s`, `unacked_restore_throttle=1`.
  - Submitted 10-candidate async batch (`task_id=8924e5b3-37d8-4131-832b-a8c956da8ebb`, `operation_id=e2405155-400f-477f-832d-a4a15d4c6791`), confirmed strictly in-flight in worker logs, then sent `docker kill -s SIGKILL tip-staging-celery-worker-1`.
  - Immediately after kill: Redis DB 1 `HLEN unacked = 1`.
  - Started replacement worker container: task automatically redelivered and completed in **`23.25 s`** (`final_status = "completed"`), persisting **`10/10`** `matching_results` rows (`10` distinct candidates).
  - Post-commit replay boundary: re-dispatched the same committed task through live Redis 7 -> returned `{'status': 'completed', 'idempotent_replay': True, 'count': 10, 'model_version': 'v2'}` with **`10` total rows, `0` duplicates, and `HLEN unacked = 0`**.
  - Redis outage fail-fast (`04_redis_celery_sigkill.json`): pausing Redis -> HTTP `503` in `1.52 s` (`0` partial rows), auto-recovers on unpause.
- **Status:** **`FIXED_AND_VERIFIED`**.

---

## 7. Frontend Multi-Tab Authentication Verification (F-07 & Playwright)

Captured in `artifacts/staging_verification/05_frontend_auth.json`, `19_playwright_multitab_auth.json`, and `21_post_remediation_regressions.json`:

- **Real Race Condition Caught by Chromium E2E:** During live 2-tab Playwright execution against Nginx + 2 backend replicas + PG16, Chromium exposed a staggered-401 race in `frontend/src/api/client.ts`: when Tab 1 completed token rotation before Tab 2's 401 response arrived, Tab 2 previously compared only `currentRefresh !== initialRefreshToken` (both already equal to the newly rotated refresh token) instead of checking whether `currentAccess` already differed from the `failedAccessToken` sent on the 401 request.
- **Fix Implemented:**
  - `frontend/src/api/client.ts`: Threaded `failedAccessToken` into `tryRefreshToken()` / `executeRefreshLocked()` to short-circuit cleanly when another tab has already rotated the access token; added `'switched'` broadcast event support.
  - `frontend/src/context/AuthContext.tsx`: Handled `BroadcastChannel` `'switched'` events to refresh user context live across tabs on login/register.
  - `frontend/src/__tests__/authRefresh.test.ts`: Added staggered-401 regression test (`10/10` Vitest tests passing) and fixed `navigator.locks` teardown.
  - `frontend/e2e/multitab-auth.spec.ts` + `frontend/playwright.config.ts`: Added real Chromium multi-tab E2E suite.
- **Live Real-Chromium Staging Results (`19_playwright_multitab_auth.json`):**
  - Target: `http://127.0.0.1:18080` (Nginx -> `backend-1` + `backend-2` -> PostgreSQL 16 + Redis 7), `exit_code=0` in **`13.20 s`** (`1 passed, 0 failed, 0 flaky`):
    1. Two browser tabs sharing an authenticated session -> **PASS**
    2. Simultaneous expired-token 401 across Tab 1 + Tab 2 -> **exact `1` `/api/v1/auth/refresh` HTTP `200`** via real Chromium Web Locks (`navigator.locks`) -> **PASS**
    3. Real PostgreSQL refresh token rotation verified via `/api/v1/auth/me` (`200`, zero token-family revocation) -> **PASS**
    4. Live cross-tab account switch (Account A -> Account B) propagated automatically to Tab 2 via `BroadcastChannel` -> **PASS**
    5. Cross-tab logout propagation cleared Tab 2 session & redirected to login -> **PASS**
    6. Corrupted refresh token failure recovery landed cleanly on login with zero infinite loops and cleanly re-authenticated -> **PASS**
- **Status:** **`FIXED_AND_VERIFIED`**.

---

## 8. ML Serving Verification (F-03, F-08, F-10, F-12)

Captured in `artifacts/staging_verification/06_ml_serving.json`, `07_remote_inference_auth.json`, and `21_post_remediation_regressions.json`:

- **Model Governance (F-03 Preserved):** All four registered models (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`) remain intact, checksum-verified, synthetic-only, and strictly locked in **`stage="experimental"`** (`any_synthetic_model_in_production = false`).
- **Model B Feature Parity (`ranking_feature_contract:v2`):** Live remote Linux staging parity `sim_mae=0.0`, `conf_mae=0.0`, `local_vs_remote=0.0`.
- **CrossAttention Stage-2:** `14/14` non-zero finite gradients and `0.051301` active Stage-2 score delta verified inside Linux `ml-inference`.
- **Remote Service JWT Auth (`F-10`):** Missing/bad-sig/expired=`401`, wrong aud/scope=`403`, valid HS256=`200` (`23.5 ms`); `ml-inference` outage fail-closed `503` (zero local fallback, `4.05 s` recovery).

---

## 9. Resume and Document Security (F-11)

Captured in `artifacts/staging_verification/08_clamav_docs_pii.json`:

- Live `ClamAV 1.5.5/28224` (`3,628,216` signatures): EICAR blocked (`422`, profile untouched), clean TXT/DOCX/PDF passed (`200`), image-only PDF classified `requires_ocr=True`, DOCX path-traversal & XXE blocked (`422`), ClamAV outage fail-closed (`503` in `4.01 s`, `13.7 s` recovery), and **0** leaked emails, phones, JWTs, or passwords across 4 container log streams.

---

## 10. Security Hardening: Prod Docs, Headers, TLS & Secrets (STG-SEC-01, STG-SEC-02, STG-SEC-03)

Captured in `artifacts/staging_verification/09_tls_secrets.json` and `16_stg_sec01_sec02_live_nginx.json`:

- **STG-SEC-01 (`FIXED_AND_VERIFIED`):** `backend/app/main.py` sets `docs_url=None`, `redoc_url=None`, `openapi_url=None` when `cfg.app_env == "production"` (preserving `/docs`, `/redoc`, `/openapi.json` in `development`/`test`). Verified live on staging (`APP_ENV=production`): `/docs=404`, `/redoc=404`, `/openapi.json=404` on both direct FastAPI (`18001`) and Nginx (`18080`).
- **STG-SEC-02 (`FIXED_AND_VERIFIED`):** Established strict single-owner header policy — `infrastructure/nginx/nginx.conf` uses `proxy_hide_header` + single `add_header ... always` for edge headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`), removes deprecated `X-XSS-Protection`, and sets SPA CSP on `/`; FastAPI sets strict API CSP (`default-src 'none'; frame-ancestors 'none'`) and attaches security headers on all error/rate-limit responses too. Verified live through Nginx with **`no_duplicates=true`**, **`required_present=true`**, and **`x_xss_protection_absent=true`** across **`200` (API & SPA), `302`, `401`, `403`, `404`, and `503`**.
- **STG-SEC-03 (`NOT_VERIFIED` — External Infrastructure Required):**
  - Application support added & unit-tested: opt-in `ENABLE_HSTS` (`False` by default, never emitted over HTTP) and `HSTS_MAX_AGE_SECONDS` (`31536000`) in `backend/app/core/config.py` and `backend/app/main.py`; production secret startup guards reject placeholder `JWT_SECRET_KEY` and `INFERENCE_SERVICE_SECRET`; zero secrets baked into Docker image layers.
  - **Exact Deployment Requirements Before Production:**
    1. Terminate TLS 1.3 (disable TLS 1.0/1.1) at public edge/ingress with automated ACME/CA certificate rotation (e.g., cert-manager / ALB / Cloudflare / Nginx TLS server block).
    2. Enable `ENABLE_HSTS=true` (or edge `Strict-Transport-Security: max-age=31536000; includeSubDomains`) strictly behind verified HTTPS.
    3. Provision and rotate `POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, `INFERENCE_SERVICE_SECRET`, and `GRAFANA_ADMIN_PASSWORD` from a managed secret store (HashiCorp Vault, AWS Secrets Manager, GCP Secret Manager, or Kubernetes External Secrets Operator) — never via static `.env` files on disk.
    4. Verify live `curl -I https://<staging-domain>` and `openssl s_client -tls1_3` against the public staging ingress.

---

## 11. Distributed Rate Limiting (F-14)

Captured in `artifacts/staging_verification/10_rate_limit.json`:

- Alternating `18` auth requests across `backend-1` & `backend-2` sharing Redis 7 (`RATE_LIMIT_AUTH_PER_MINUTE=15`): exact `15` allowed, `3` blocked (`429`), SHA-256 hashed keys (`raw_ip_exposed_in_redis_keys=False`), `PTTL=49,164 ms`, Redis pause -> fail-closed `503` in `1.88 s`.

---

## 12. GPU & CUDA Container Verification (STG-BUG-02)

Captured in `artifacts/staging_verification/20_stg_bug02_gpu_cuda_verified.json`:

- **Root Cause:** `infrastructure/docker/Dockerfile.gpu` referenced nonexistent Docker Hub tag `nvidia/cuda:12.4.1-runtime-ubuntu24.04`.
- **Fix:** Migrated both build and runtime stages to published `nvidia/cuda:12.6.3-runtime-ubuntu24.04` with PyTorch `cu126` (`torch 2.14.1+cu126`, Python 3.12, non-root `mluser` uid `999`, `STOPSIGNAL SIGTERM`).
- **Live Verification Results (`NVIDIA GeForce GTX 1650`, Driver `581.83`, `4096 MiB` VRAM):**
  - Image build: `tip-ml-gpu:verified` (`sha256:6206a37d...08d`, `5,288.21 MB`, `exit 0`).
  - `nvidia-smi` inside container (`--gpus all`): `exit 0`, `CUDA Version 12.6.3`, `NVIDIA GeForce GTX 1650`.
  - PyTorch CUDA runtime: `torch.cuda.is_available() == True`, `torch_version = 2.14.1+cu126`, `512x512` GPU matmul = **`56.18 ms`**.
  - All 4 registered models (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`) executed end-to-end on CUDA:
    - Peak VRAM allocated: **`29.82 MB`** (reserved: `52.0 MB`).
    - CPU-vs-GPU numerical parity: matching abs diff = **`0.0001`**, ranking abs diff = **`0.0001`**.
    - Skill gap matched skills = `2`; career paths = `3` (`is_hiring_probability = False`).
  - Non-GPU CPU fallback (`docker run` without `--gpus`): `cuda_available_without_gpu = False`, `resolved_device = "cpu"`, matching succeeded cleanly without false GPU claims.
- **Status:** **`FIXED_AND_VERIFIED`**.

---

## 13. Load Test Before / After Comparison (STG-BUG-01)

Captured in `artifacts/staging_verification/13_locust_load.json` (before fix) and `18_stg_bug01_post_fix_locust.json` (after fix) using identical `locust -f scripts/locustfile.py` profiles against Nginx (`127.0.0.1:18080`) -> 2 backend replicas -> remote `ml-inference` -> PostgreSQL 16 + Redis 7:

- **Root Cause (`STG-BUG-01`):** `InferenceEngine.rank_candidates()` (`ml/inference/engine.py`) ran inside `self._executor` (`ThreadPoolExecutor(max_workers=2)`) and called `self.batch_match()`, which re-submitted to the same 2-worker executor — deadlocking under `>= 2` concurrent ranking requests until the 15-second timeout fired (`503`).
- **Fix:** Extracted synchronous `_batch_match_sync()` called directly by `rank_candidates()` on its active worker thread, plus a thread-local re-entrancy guard in `_run_with_timeout()` (keeping `max_workers=2` strictly bounded — no unbounded thread pools or timeout inflation).

### Before vs. After Load Test Comparison

| Profile | Metric | Before Fix (`13_locust_load.json`) | After Fix (`18_stg_bug01_post_fix_locust.json`) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Smoke (2u / 20s)** | Total Requests | `22` | **`80`** | **`+263.6%`** |
| **Smoke (2u / 20s)** | Total Failures (Error Rate) | `2` (`9.09%`) | **`0` (`0.0%`)** | **`-100%`** |
| **Smoke (2u / 20s)** | Ranking Endpoint Failures | `2 / 4` (`50%`) | **`0 / 12` (`0.0%`)** | **`-100%`** |
| **Smoke (2u / 20s)** | P50 / P95 / P99 Latency | `51 / 15,000 / 15,000 ms` | **`45 / 100 / 210 ms`** | **P95 `-99.3%`** |
| **Smoke (2u / 20s)** | Throughput | `1.23 RPS` | **`4.16 RPS`** | **`+238.2%`** |
| **Baseline (8u / 40s)** | Total Requests | `229` | **`575`** | **`+151.1%`** |
| **Baseline (8u / 40s)** | Total Failures (Error Rate) | `4` (`1.75%`) | **`0` (`0.0%`)** | **`-100%`** |
| **Baseline (8u / 40s)** | Ranking Endpoint Failures | `4 / 28` (`14.3%`) | **`0 / 111` (`0.0%`)** | **`-100%`** |
| **Baseline (8u / 40s)** | P50 / P95 / P99 Latency | `48 / 180 / 15,000 ms` | **`45 / 93 / 180 ms`** | **P99 `-98.8%`** |
| **Baseline (8u / 40s)** | Throughput | `7.16 RPS` | **`14.77 RPS`** | **`+106.3%`** |
| **Post-Load DB Integrity** | Duplicate `matching_results` Rows | `0` | **`0`** | Clean |

- **Status:** **`FIXED_AND_VERIFIED`**.

---

## 14. Full Regression & Static Analysis Gates

Captured in `artifacts/staging_verification/21_post_remediation_regressions.json`:

| Check | Exact Command | Observed Result |
| :--- | :--- | :--- |
| **Full ML + Backend Pytest** | `.\.venv\Scripts\pytest.exe ml/tests backend/tests -q --tb=short` | **PASS** — **`53 passed, 0 failed, 1 skipped`** (`ml/tests/test_models.py:149` skipped on local CPU PyTorch wheel; verified live in `tip-ml-gpu:verified`) |
| **Python Linter** | `.\.venv\Scripts\ruff.exe check backend ml scripts` | **PASS** — `All checks passed!` (`0` errors) |
| **Python Type Checker** | `.\.venv\Scripts\mypy.exe backend/app ml` | **PASS** — `Success: no issues found in 85 source files` (`0` errors) |
| **Frontend TypeScript + Vitest + Vite** | `npm run lint && npm test && npm run build` | **PASS** — `0` TS errors, **`10/10` Vitest passed**, clean Vite production bundle |
| **Frontend Real Chromium E2E** | `npx playwright test --reporter=json` (against live Nginx `18080`) | **PASS** — **`1/1` passed** (`0` failed, `0` flaky, `13.20 s`) |
| **Docker Compose Validation** | `docker compose config --quiet` (`dev`, `prod`, `gpu`) | **PASS** — `0 / 0 / 0` |
| **MLflow Sequential Runs (Linux)** | `15_regressions_security.json` | **PASS** — `4` distinct Run IDs across 4 experiments |

---

## 15. Remaining Risks & Non-Production Blockers

1. **`STG-SEC-03` [P2 — External Infrastructure, `NOT_VERIFIED`]:** Public TLS 1.3 termination, HSTS over verified HTTPS, and external secret management (Vault/KMS/K8s External Secrets) must be provisioned and verified on a real cloud Linux staging environment before production cutover.
2. **P0 Production ML Governance Blocker (F-03 — Preserved):** All four registered models (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`) remain trained solely on synthetic benchmark data (`stage="experimental"`) with zero real-world hiring outcome validation, consent governance, or demographic fairness auditing.
3. **Observability Alert Coverage [P2]:** Expand `infrastructure/prometheus/alerts.yml` with explicit infrastructure alerts for PostgreSQL down, Redis down, ClamAV down, and Celery queue depth/age before production operations.

---

## 16. Final Verdict

- **Linux Staging Status:** **`LINUX STAGING PARTIALLY VERIFIED`** *(all 6 locally verifiable staging findings — `STG-BUG-01`, `STG-BUG-02`, `STG-BUG-03`, `STG-SEC-01`, `STG-SEC-02`, and Playwright Multi-Tab Auth — are `FIXED_AND_VERIFIED`; only external infrastructure verification `STG-SEC-03` remains `NOT_VERIFIED` on a local WSL2 workstation).*
- **Platform Production Status:** **`NOT READY FOR PRODUCTION`** *(blocked by F-03 synthetic-only `experimental` models requiring real-world hiring validation & demographic fairness auditing, plus `STG-SEC-03` external TLS 1.3 / managed secrets provisioning).*
