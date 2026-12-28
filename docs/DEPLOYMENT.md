# Deployment & Operations Guide

## Deployment Profiles

### 1. Local Standalone Development (No Docker Required)
```bash
# 1. Create venv & install PyTorch CPU + dependencies
python -m venv .venv
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Generate dataset and train all 4 PyTorch models
python scripts/train_all.py

# 3. Run database migrations
alembic -c backend/alembic.ini upgrade head

# 4. (Optional) Seed synthetic demo org & records
python scripts/seed_demo.py

# 5. Start Standalone ML Inference Service (port 8001)
uvicorn ml.inference.server:app --host 127.0.0.1 --port 8001

# 6. Start Backend API (port 8000, routing to remote inference)
# Set INFERENCE_MODE=remote INFERENCE_SERVICE_URL=http://127.0.0.1:8001
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 7. Start Frontend Dashboard (port 5173)
cd frontend && npm ci && npm run dev
```

### 2. Full Stack via Docker Compose (CPU Deployment)
All Python services (`backend`, `ml-inference`, `celery-worker`, `mlflow`) share the single built `tip-backend:latest` image (`infrastructure/docker/Dockerfile.backend`), preventing duplicate BuildKit unpacking.

```bash
cp .env.example .env
# Edit .env with strong JWT_SECRET_KEY and INFERENCE_SERVICE_SECRET (>= 32 chars)
docker compose build backend frontend
docker compose up -d
```

Services & Healthchecks:
- **Unified App (Nginx, `edge_net`)**: `http://localhost:8080` (`GET /health`)
- **Backend API (`edge_net` + `internal_net`)**: `http://127.0.0.1:8000/ready` (the one-shot `migrate` service runs `alembic upgrade head` first)
- **Standalone ML Inference (`internal_net` only)**: `http://ml-inference:8001/ready` (requires service JWT on `/v1/*`)
- **Celery Worker (`internal_net` only)**: `celery -A backend.app.workers.celery_app:celery_app inspect ping --timeout 5`
- **MLflow (`internal_net`)**: `http://127.0.0.1:5000/health`
- **PostgreSQL 16 (`internal_net`)**: `pg_isready`
- **Redis 7 (`internal_net`)**: `redis-cli ping`
- **Prometheus & Grafana (`internal_net`)**: `http://127.0.0.1:9090/-/healthy`, `http://127.0.0.1:3001/api/health`

### 3. Production-Oriented Overlay
`docker-compose.prod.yml` enforces required secrets (`POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, `INFERENCE_SERVICE_SECRET`), sets `APP_ENV=production`, `INFERENCE_MODE=remote`, `RATE_LIMIT_BACKEND=redis`, `CLAMAV_ENABLED=true`, marks `internal_net` as `internal: true`, and clears host port bindings on PostgreSQL, Redis, MLflow, Backend, and Prometheus. Only Nginx is public; Grafana listens on the host's loopback interface.

```bash
export POSTGRES_PASSWORD="..."
export JWT_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export INFERENCE_SERVICE_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export GRAFANA_ADMIN_PASSWORD="replace-with-strong-password"
export CORS_ORIGINS="https://tip.example.com"
export PUBLIC_BASE_URL="https://tip.example.com"
docker compose -f docker-compose.yml -f docker-compose.prod.yml build backend frontend
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

See [the runbook](../PRODUCTION_DEPLOYMENT_RUNBOOK.md) for backup, restore, upgrade, and incident steps.

### 4. GPU-Enabled Inference Overlay (NVIDIA Container Toolkit)
`infrastructure/docker/Dockerfile.gpu` uses `nvidia/cuda:12.4.1-runtime-ubuntu24.04` with native Python 3.12, PyTorch `cu124` wheels, multi-stage venv isolation, non-root `mluser`, and `STOPSIGNAL SIGTERM`.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build ml-inference
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

## Operational Checklist & Hardening Notes
- **Fail-Fast Broker & Rate Limiting**: Celery publishing uses a bounded `2s` connection check (`connection_for_write` + `ensure_connection(max_retries=0)`) returning HTTP `503` instead of hanging during Redis outages. Sensitive routes fail closed (`503`) under Redis rate-limiter outages in production.
- **Platform Admin Bootstrap (F-01)**: Use `python scripts/bootstrap_platform_admin.py --email <admin-email>` out-of-band; never via tenant API routes.
- **Graceful Shutdown**: `STOPSIGNAL SIGTERM` in Dockerfiles + FastAPI lifespan shuts down inference pools and HTTP clients cleanly.
- **Persistent Storage**: Named Docker volumes preserve PostgreSQL (`postgres_data`), Redis AOF (`redis_data`), uploads (`uploads_data`), Prometheus, and Grafana state; bind mounts expose `models_store` and `mlruns`.
