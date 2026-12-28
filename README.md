# Talent Intelligence Platform

A production-oriented, multi-tenant **AI Talent Intelligence Platform** powered by custom **PyTorch** deep learning models, **FastAPI**, **PostgreSQL / SQLAlchemy 2.x**, **Celery / Redis**, **MLflow**, **DVC**, **Prometheus / Grafana**, and a **React + TypeScript + Tailwind CSS** enterprise dashboard.

## Capabilities
- **Multi-Tenant SaaS Backend**: Argon2id password hashing, JWT access tokens, single-use refresh token rotation with reuse-attack family revocation, 5-role RBAC, strict tenant isolation, optimistic concurrency locking, idempotency keys, and PII-redacted structured JSON logging.
- **Secure Resume Ingestion**: Magic-byte & extension validation (`.pdf`, `.docx`, `.txt`), pluggable malware scanner (blocks EICAR & binaries), prompt-injection directive filtering, deterministic ESCO/O*NET skill extraction, and privacy anonymization/deletion workflows.
- **4 Custom PyTorch Models (`ml/models/`)**:
  1. **Model A — Semantic Matching**: Dual-Encoder Transformer + structured feature fusion + L2 projection + optional Cross-Attention + contrastive InfoNCE with hard-negative mining + validation-fit Platt calibration head (never conflates cosine similarity with probability).
  2. **Model B — Candidate Learning-to-Rank**: Residual-gated PyTorch LTR network supporting Pointwise, Pairwise (RankNet), and Listwise (ListNet) objectives, benchmarked against a reproducible scikit-learn GBDT baseline with gradient feature attributions.
  3. **Model C — Skill Gap Prediction**: Multi-head neural gap, importance, and transferability estimator strictly grounded in ESCO/O*NET taxonomy edges.
  4. **Model D — Career Path Recommendation**: Multi-label PyTorch recommender surfacing plausible role transitions and required skill bridges (explicitly labeled as non-hiring-probability recommendation scores).
- **Production Model Serving (`ml/inference/`)**: SHA-256 artifact verification, startup warm-up, `torch.inference_mode()`, CUDA AMP / CPU compatibility, bounded TTL+LRU embedding cache, chunked micro-batching, timeout guards, and standalone HTTP microservice mode.
- **MLOps & Observability**: MLflow experiment tracking, DVC DAG (`dvc.yaml`), immutable Model Registry preventing silent production overwrites, PSI/KS/Wasserstein & embedding cosine drift detection, Prometheus metrics/alerts, Grafana dashboard, and OpenTelemetry support.
- **Enterprise Dashboard (`frontend/`)**: 14 complete views (Login/Register, Overview, Candidates, Candidate Profile, Jobs, Job Details, Matching, Ranking, Skill Gaps, Career Paths, ML Monitoring, Model Versions, Training Experiments, Organization Settings) with dark/light themes, Recharts visualizations, and real API integration.

## Quick Start (Local Development)

### 1. Python Environment & Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -e ".[dev]"
```

### 2. Generate Dataset & Train All 4 PyTorch Models
```bash
python scripts/train_all.py
```
Or train/evaluate/export individual models:
```bash
python -m ml.training.train --config configs/matching.yaml
python -m ml.training.evaluate --model-name matching --model-version v1
python -m ml.training.export --model-name matching --model-version v1 --output-dir artifacts/exports
```

### 3. Run Database Migrations & Optional Synthetic Demo Seed
```bash
alembic -c backend/alembic.ini upgrade head
python scripts/seed_demo.py
# Demo credentials: demo@talent-intel.ai / DemoPassword!2026
```

### 4. Start Backend API & Frontend Dashboard
```bash
# Terminal 1 — Backend API (http://localhost:8000, Swagger at /docs)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Frontend Dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev
```

### 5. Run Full Stack via Docker Compose
```bash
cp .env.example .env
docker compose up --build -d
# Unified App: http://localhost:8080 | API: :8000 | MLflow: :5000 | Prometheus: :9090 | Grafana: :3001
```

## Verification & Testing
```bash
pytest ml/tests backend/tests -v
ruff check backend ml scripts
mypy backend/app ml
cd frontend && npm run lint && npm test && npm run build
python scripts/benchmark_inference.py
```

## Documentation Index
- [Architecture & Diagrams](docs/ARCHITECTURE.md)
- [Architectural Decision Records](docs/DECISIONS.md)
- [Implementation Status](docs/IMPLEMENTATION_STATUS.md)
- [REST API Reference](docs/API.md)
- [Database Design & Migrations](docs/DATABASE.md)
- [Datasets & Lineage](docs/DATASETS.md)
- [Model Cards & Verified Metrics](docs/MODEL_CARD.md)
- [Training Guide](docs/TRAINING_GUIDE.md)
- [Inference & Serving Guide](docs/INFERENCE_GUIDE.md)
- [MLOps & Drift Monitoring](docs/MLOPS.md)
- [Security Review](docs/SECURITY.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Testing Strategy](docs/TESTING.md)
- [Performance Benchmarks](docs/BENCHMARKS.md)
- [Contributing](docs/CONTRIBUTING.md)
