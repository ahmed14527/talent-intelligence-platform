# System Architecture — Talent Intelligence Platform

## 1. Architectural Style
The Talent Intelligence Platform uses a **modular monolith** for core SaaS business functionality (`backend/app/`) paired with an **independently importable and deployable PyTorch ML package** (`ml/`). Training workloads are strictly separated from online inference workloads so GPU/CPU training spikes never contend with user-facing API latency.

## 2. High-Level Component Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend & External Clients"]
        UI["React + TypeScript Dashboard\n(Vite + TanStack Query + Tailwind)"]
        CLI["Training / Ops CLI\n(ml.training.* / DVC)"]
    end

    subgraph Edge["Edge & Proxy"]
        NGX["Nginx Reverse Proxy\n(TLS / Rate Limit / Security Headers)"]
    end

    subgraph App["Application Modular Monolith (FastAPI)"]
        API["REST API v1\n(Auth, Candidates, Jobs,\nMatching, Ranking, Recs, MLOps)"]
        SVC["Domain Services\n(Auth, Talent, Intelligence, MLOps)"]
        REPO["Tenant-Scoped Repositories\n(SQLAlchemy 2.x)"]
        CEL["Celery Async Workers\n(Batch Match / Drift Tasks)"]
    end

    subgraph ML["PyTorch ML Platform (ml/)"]
        ENG["InferenceEngine\n(Warmup, Batching, LRU Cache,\ntorch.inference_mode)"]
        REG["Versioned Model Registry\n(SHA-256 Verified Artifacts)"]
        TRN["Config-Driven Trainer\n(Models A, B, C, D + MLflow)"]
        DRIFT["Drift Detector\n(PSI, KS, Wasserstein, Embedding Shift)"]
    end

    subgraph Data["State & Observability"]
        PG[("PostgreSQL 16\n(Multi-Tenant Normalized Schema)")]
        RD[("Redis 7\n(Broker / Cache)")]
        MLF[("MLflow Tracking Server")]
        PROM["Prometheus + Alerts"]
        GRAF["Grafana Dashboards"]
    end

    UI --> NGX --> API --> SVC --> REPO --> PG
    SVC --> ENG --> REG
    SVC --> RD --> CEL --> ENG
    CEL --> PG
    CLI --> TRN --> REG
    TRN --> MLF
    SVC --> DRIFT
    API --> PROM --> GRAF
```

## 3. Online Matching & Ranking Request Flow

```mermaid
sequenceDiagram
    participant U as Recruiter UI
    participant API as FastAPI API v1
    participant DB as PostgreSQL
    participant INF as PyTorch InferenceEngine
    participant REG as ModelRegistry

    U->>API: POST /api/v1/ranking/jobs/{job_id} (Bearer JWT)
    API->>DB: Verify active User + Membership + RBAC permission
    API->>DB: Load Job + Tenant Candidates (eager selectinload, bounded)
    API->>INF: rank_candidates(candidates, job)
    INF->>REG: Verify SHA-256 checksum (on first load + warmup)
    INF->>INF: Check BoundedTTLCache for candidate/job embeddings
    INF->>INF: Model A DualEncoder forward (torch.inference_mode)
    INF->>INF: Platt Calibration Head -> calibrated_confidence
    INF->>INF: Model B CandidateRankerNet -> LTR scores + feature attributions
    INF-->>API: Ranked candidates + ESCO/O*NET explanations
    API->>DB: Persist RankingResult + PII-free InferenceLog
    API-->>U: 200 OK JSON response + X-Request-ID
```

## 4. Core Modules & Responsibilities

| Module | Location | Responsibility |
| :--- | :--- | :--- |
| API Gateway / App API | `backend/app/api/v1/` | Versioned REST endpoints, Pydantic v2 validation, OpenAPI |
| IAM & Security | `backend/app/core/security.py`, `auth_service.py` | Argon2id hashing, JWT access + rotating refresh tokens, RBAC |
| Candidate & Job Management | `backend/app/services/talent_service.py` | Tenant-isolated CRUD, optimistic locking, safe resume upload & parsing |
| Data Engineering | `ml/datasets/`, `ml/preprocessing/` | Dataset adapters, ESCO/O*NET taxonomy, Pandera validation, prompt-injection filtering |
| PyTorch Models | `ml/models/` | Model A (Matching), Model B (Ranking), Model C (Skill Gap), Model D (Career Path) |
| Training Service | `ml/training/` | Deterministic config-driven training, AMP, checkpoints, manifests, MLflow |
| Model Registry | `ml/registry/store.py` | Immutable version storage, SHA-256 verification, stage promotion |
| Inference Service | `ml/inference/` | Warm-up, batching, TTL embedding cache, timeouts, standalone HTTP mode |
| Monitoring & Drift | `ml/monitoring/drift.py`, `backend/app/core/telemetry.py` | PSI/KS/Wasserstein/embedding drift, Prometheus metrics, OpenTelemetry |
| Background Processing | `backend/app/workers/` | Celery tasks for async batch matching with DB-persisted task status |
