# Talent Intelligence Platform

A multi-tenant **AI Talent Intelligence Platform** built with custom **PyTorch** deep learning models, **FastAPI**, **PostgreSQL 16 / SQLAlchemy 2.x**, **Alembic**, **Celery / Redis 7**, **MLflow**, **DVC**, **Prometheus / Grafana**, and a **React + TypeScript + Tailwind CSS** enterprise dashboard.

> **Governance Notice:** All currently registered models (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`) are trained on synthetic benchmark data and remain locked in `stage="experimental"` under the fail-closed registry gate. Do not promote synthetic-only models to production without real-world consented training/evaluation data and demographic fairness auditing.

---

## Key Capabilities

- **Multi-Tenant SaaS Backend & IAM**: Argon2id password hashing, short-lived JWT access tokens, atomic single-use refresh token rotation with reuse-attack family revocation, 5-role RBAC (13 permissions) with strict role hierarchy, consent-based hashed organization invitations, atomic ownership transfers, platform-admin separation (`User.is_platform_admin` for global model promotion), optimistic concurrency locking, durable database idempotency keys, Redis Lua distributed sliding-window rate limiting, and PII-redacted structured JSON logging.
- **Secure Resume Ingestion**: Quarantine-before-parse pipeline with extension allowlist (`.pdf`, `.docx`, `.txt`), magic-byte verification, native TCP ClamAV (`zINSTREAM`) malware scanning (fail-closed `503` in production), DOCX ZIP-bomb / path-traversal / XXE defenses, `pypdf` compressed PDF extraction (`requires_ocr` flag for scanned PDFs), prompt-injection directive filtering, deterministic ESCO/O\*NET skill normalization, and full candidate + child-record PII anonymization.
- **4 Custom PyTorch Models (`ml/models/`)**:
  1. **Model A — Semantic Matching (`matching:v2`)**: Dual-Encoder Transformer + structured feature fusion + L2 projection + active Stage-2 Cross-Attention reranking + contrastive InfoNCE with hard-negative mining + validation-fit Platt calibration head.
  2. **Model B — Candidate Learning-to-Rank (`ranking:v3`)**: Residual-gated PyTorch LTR network (`Pointwise` / `Pairwise` / `Listwise`) trained via 3-fold out-of-fold Model A predictions under canonical `ranking_feature_contract:v2` for zero training-serving skew (`sim_mae=0.0`, `conf_mae=0.0`).
  3. **Model C — Skill Gap Prediction (`skill_gap:v2`)**: Multi-head neural gap, importance, and transferability estimator strictly grounded in taxonomy edges.
  4. **Model D — Career Path Recommendation (`career_path:v2`)**: Multi-label PyTorch recommender surfacing plausible role transitions and required skill bridges (`is_hiring_probability: false`).
- **Authenticated Remote Model Serving (`ml/inference/`)**: Standalone HTTP inference service (`ml/inference/server.py`) enforcing short-lived HS256 service JWTs (`iss=tip-backend`, `aud=tip-ml-inference`, `scope=ml:infer`), SHA-256 checkpoint verification, warm-up, `torch.inference_mode()`, CPU/CUDA support, bounded TTL+LRU embedding cache, and zero silent fallback in `INFERENCE_MODE=remote`.
- **Enterprise Dashboard (`frontend/`)**: 14 views with dark/light themes, Recharts visualizations, and single-flight + Web Locks / `BroadcastChannel` concurrent JWT refresh coordination.

---

## Prerequisites

- **Python** `3.12+`
- **Node.js** `20+` / **npm** `10+`
- **Docker** `24+` & **Docker Compose** `v2+` (for full containerized stack)
- *(Optional)* **NVIDIA Container Toolkit** + CUDA 12.4 compatible driver (for GPU inference overlay)

---

## Option 1: Run Locally (Without Docker — Fastest Dev Setup)

### 1. Create Virtual Environment & Install Dependencies
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -e ".[dev]"
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -e ".[dev]"
```

### 2. Configure Environment (`.env`)
```bash
cp .env.example .env
```
For standalone local dev with SQLite (`tip_dev.db`), set `DATABASE_URL=sqlite:///./tip_dev.db` (or pass it in your shell). For local PostgreSQL, update `DATABASE_URL` with your Postgres credentials.

### 3. Run Database Migrations & Optional Demo Seed
```powershell
# Windows PowerShell (SQLite local dev)
$env:DATABASE_URL = "sqlite:///./tip_dev.db"
alembic -c backend/alembic.ini upgrade head
python scripts/seed_demo.py
# Synthetic demo login: demo@talent-intel.ai / DemoPassword!2026
```

```bash
# Linux / macOS (SQLite local dev)
export DATABASE_URL="sqlite:///./tip_dev.db"
alembic -c backend/alembic.ini upgrade head
python scripts/seed_demo.py
```

### 4. Bootstrap a Platform Superuser (Out-of-Band CLI)
Global model promotion (`POST /api/v1/ml/models/promote`) requires `is_platform_admin=True`. First register a normal user via `/api/v1/auth/register` (or use `demo@talent-intel.ai`), then grant platform admin privilege via the audited CLI:

```bash
python scripts/bootstrap_platform_admin.py \
  --email admin@talent-intel.ai \
  --action grant \
  --reason "Initial platform admin bootstrap"
```
*(Add `--database-url sqlite:///./tip_dev.db` when targeting local SQLite directly.)*

### 5. Start the Application

#### Mode A — Local In-Process Inference (2 Terminals)
```powershell
# Terminal 1 — Backend API (http://localhost:8000 | Swagger: http://localhost:8000/docs)
$env:DATABASE_URL = "sqlite:///./tip_dev.db"
$env:INFERENCE_MODE = "local"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Frontend Dashboard (http://localhost:5173)
cd frontend
npm ci
npm run dev
```

#### Mode B — Standalone Authenticated Remote Inference (3 Terminals)
```powershell
# Shared secret (>= 32 chars) across both services
$env:INFERENCE_SERVICE_SECRET = "dev-only-inference-service-secret-replace-in-prod-000000"

# Terminal 1 — Standalone ML Inference Service (http://127.0.0.1:8001)
uvicorn ml.inference.server:app --host 127.0.0.1 --port 8001

# Terminal 2 — Backend API wired to remote inference
$env:DATABASE_URL = "sqlite:///./tip_dev.db"
$env:INFERENCE_MODE = "remote"
$env:INFERENCE_SERVICE_URL = "http://127.0.0.1:8001"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 3 — Frontend Dashboard
cd frontend
npm run dev
```

---

## Option 2: Run Full Stack via Docker Compose

In [docker-compose.yml](docker-compose.yml), `backend`, `ml-inference`, `celery-worker`, and `mlflow` all share a single image (`tip-backend:latest`), so building `backend` and `frontend` builds everything once without duplicate layers.

### 1. Build & Start (Development Stack)
```bash
cp .env.example .env
# Edit .env and set strong JWT_SECRET_KEY and INFERENCE_SERVICE_SECRET (>= 32 chars)

docker compose build backend frontend
docker compose up -d
```

### 2. Verify Health & View Logs
```bash
docker compose ps
docker compose logs -f backend ml-inference celery-worker
```

Default local endpoints:
- **Unified App (Nginx):** `http://localhost:8080` (`GET /health`, `GET /ready`)
- **Backend API & Docs:** `http://127.0.0.1:8000/docs`
- **MLflow Tracking UI:** `http://127.0.0.1:5000`
- **Prometheus:** `http://127.0.0.1:9090`
- **Grafana:** `http://127.0.0.1:3001` (default `admin` / `admin`)
- *(Note: `ml-inference` runs on internal network `http://ml-inference:8001` only.)*

### 3. Rebuild Containers After Code or Dependency Changes
```bash
# Standard rebuild (uses layer cache) & recreate containers
docker compose build backend frontend
docker compose up -d --force-recreate

# Clean rebuild without cache (after pyproject.toml or package.json updates)
docker compose build --no-cache backend frontend
docker compose up -d --force-recreate

# Rebuild only the frontend
docker compose up -d --build --no-deps frontend
```

### 4. Stop Containers
```bash
# Stop and remove containers (KEEPS PostgreSQL/Redis volumes)
docker compose down

# Stop and WIPE all persistent volumes (fresh empty database)
docker compose down -v
```

### 5. Production-Oriented Overlay
[docker-compose.prod.yml](docker-compose.prod.yml) requires explicit secrets, enables `APP_ENV=production`, `INFERENCE_MODE=remote`, `RATE_LIMIT_BACKEND=redis`, `CLAMAV_ENABLED=true`, marks `internal_net` as `internal: true`, and removes host port publishing from internal services:

```bash
export POSTGRES_PASSWORD="replace-with-strong-db-password"
export JWT_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export INFERENCE_SERVICE_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export GRAFANA_ADMIN_PASSWORD="replace-with-strong-password"
export CORS_ORIGINS="https://tip.example.com"
export PUBLIC_BASE_URL="https://tip.example.com"

docker compose -f docker-compose.yml -f docker-compose.prod.yml build backend frontend
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --force-recreate
```

See [PRODUCTION_DEPLOYMENT_RUNBOOK.md](PRODUCTION_DEPLOYMENT_RUNBOOK.md) for backup, restore, upgrade, and incident steps, and [PRODUCTION_READINESS_STATUS.md](PRODUCTION_READINESS_STATUS.md) for what is still open.

### 6. GPU Inference Overlay (NVIDIA CUDA 12.4)
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build backend frontend ml-inference
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --force-recreate
```

---

## ML Training, Evaluation & Export

Existing registered experimental artifacts live in `models_store/` (`matching:v2`, `ranking:v3`, `skill_gap:v2`, `career_path:v2`). To train new immutable versions or recompute evaluations:

```bash
# Train all 4 PyTorch models (candidate-disjoint splits + train-only tokenizer + MLflow tracking)
python scripts/train_all.py

# Train / evaluate / export an individual model
python -m ml.training.train --config configs/matching.yaml
python -m ml.training.train --config configs/ranking.yaml
python -m ml.training.evaluate --model-name ranking --model-version v3 --recompute
python -m ml.training.export --model-name matching --model-version v2 --output-dir artifacts/exports
```

---

## Testing, Static Analysis & Benchmarks

```bash
# 1. Full ML + Backend pytest suite (includes F-01..F-14 security, leakage & reliability regressions)
pytest ml/tests backend/tests -v

# 2. Python linting & static type checking
ruff check backend ml scripts
mypy backend/app ml

# 3. Frontend strict TypeScript check, Vitest suite & production build
cd frontend && npm run lint && npm test && npm run build

# 4. Live two-process remote-inference E2E verification & latency benchmark
python scripts/verify_remote_inference_live_bench.py

# 5. Local in-process PyTorch inference benchmark
python scripts/benchmark_inference.py

# 6. Live PostgreSQL 16 + Redis 7 concurrency & distributed rate-limit integration
#    (requires running PostgreSQL 16 and Redis 7)
python scripts/verify_postgres_redis_integration.py
```

---

## Documentation Index

- [Architecture & Diagrams](docs/ARCHITECTURE.md)
- [Architectural Decision Records](docs/DECISIONS.md)
- [REST API Reference](docs/API.md)
- [Database Design & Migrations](docs/DATABASE.md)
- [Datasets & Lineage](docs/DATASETS.md)
- [Model Cards & Verified Metrics](docs/MODEL_CARD.md)
- [Training Guide](docs/TRAINING_GUIDE.md)
- [Inference & Serving Guide](docs/INFERENCE_GUIDE.md)
- [MLOps & Drift Monitoring](docs/MLOPS.md)
- [Security Architecture & Controls](docs/SECURITY.md)
- [Deployment & Operations Guide](docs/DEPLOYMENT.md)
- [Testing Strategy & Results](docs/TESTING.md)
- [Performance Benchmarks](docs/BENCHMARKS.md)
- [Independent Audit Report](docs/INDEPENDENT_AUDIT_REPORT.md)
- [Production Hardening Remediation Report](docs/PRODUCTION_HARDENING_REMEDIATION_REPORT.md)
- [Production Hardening Status Tracker](docs/PRODUCTION_HARDENING_STATUS.md)
- [Contributing](docs/CONTRIBUTING.md)
