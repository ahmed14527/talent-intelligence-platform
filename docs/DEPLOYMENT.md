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

# 5. Start Backend API (port 8000)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Start Frontend Dashboard (port 5173)
cd frontend && npm install && npm run dev
```

### 2. Full Stack via Docker Compose (CPU Deployment)
```bash
cp .env.example .env
# Edit .env with a strong JWT_SECRET_KEY
docker compose up --build -d
```
Services exposed:
- **Unified App (Nginx)**: `http://localhost:8080`
- **Backend API & Swagger Docs**: `http://localhost:8000/docs`
- **Standalone ML Inference Service**: `http://localhost:8001/health`
- **MLflow Tracking UI**: `http://localhost:5000`
- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3001` (default `admin` / `admin`)

### 3. Production-Oriented Overlay
```bash
export APP_ENV=production
export JWT_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
docker compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d
```

### 4. GPU-Enabled Inference Overlay (NVIDIA Container Toolkit)
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

## Operational Checklist
- **Health Checks**: `/health` (liveness) and `/ready` (DB + verified matching model loaded).
- **Graceful Shutdown**: FastAPI lifespan shuts down inference thread pools and frees GPU caches on SIGTERM.
- **Persistent Storage**: Named Docker volumes preserve PostgreSQL (`postgres_data`), Redis AOF (`redis_data`), uploads (`uploads_data`), Prometheus, and Grafana state; bind mounts expose `models_store` and `mlruns`.
