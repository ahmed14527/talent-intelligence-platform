# Architectural Decision Records (ADRs)

This file records every significant architectural, machine learning, infrastructure, and security decision made during the implementation of the Talent Intelligence Platform.

---

## ADR-001: Modular Monolith Backend with Dedicated ML Package & Serving Boundary
- **Status**: Accepted
- **Context**: A talent platform spans IAM, tenant management, candidate/job CRUD, async workflows, model training, and online neural inference. Splitting every business domain into microservices adds operational overhead, distributed transaction bugs, and deployment complexity without scale justification.
- **Decision**: Implement the application backend as a **modular monolith** (`backend/app/`) with strict module boundaries (API -> Service -> Repository -> ORM) and keep ML training, evaluation, registry, and inference in an independently importable/deployable `ml/` package. Online inference is served through a dedicated `InferenceEngine` abstraction that can run either in-process (for single-node / dev deployments) or behind an independent HTTP service (`ml/inference/server.py`) via `INFERENCE_MODE=remote`.
- **Consequences**: Strong transactional consistency for tenant/candidate/job writes; zero coupling between training workloads and HTTP request handlers; clear horizontal scaling path for inference workers.

## ADR-002: Custom Compact PyTorch Transformer Architecture vs. Large Pretrained Checkpoints
- **Status**: Accepted
- **Context**: Local target hardware has 12 CPU cores, an NVIDIA GTX 1650 (4 GB VRAM), and ~16.9 GB free disk space. Large pretrained models (e.g., 400MB–1.5GB HF checkpoints) risk OOM on 4 GB VRAM, slow CPU inference, and break air-gapped or offline environments.
- **Decision**: Implement **custom PyTorch Transformer encoders** (`TalentTransformerEncoder` using `nn.TransformerEncoderLayer` with pre-LayerNorm, attention pooling, and subword BPE tokenization via Hugging Face `tokenizers`) for Model A (Candidate-Job Dual-Encoder + optional Cross-Attention), alongside structured feature fusion. Also provide an optional Hugging Face `AutoModel` backbone switch in config (`backbone_type: "custom_transformer" | "hf_pretrained"`) for environments with larger GPUs and network access.
- **Consequences**: Fast, reproducible end-to-end training and CPU/GPU inference (<20ms single inference on CPU), zero external network dependency for tests/CI, and full PyTorch ownership of weights, gradients, InfoNCE loss, hard-negative mining, and calibration.

## ADR-003: Separation of Cosine Similarity and Calibrated Confidence
- **Status**: Accepted
- **Context**: Raw cosine similarity of L2-normalized embeddings lies in `[-1, 1]` and depends on training temperature; presenting it as a probability misleads recruiters and breaks downstream thresholds.
- **Decision**: Model A outputs both `raw_similarity` (cosine similarity) and `calibrated_confidence` produced by a **Platt-scaling / logistic calibration head** fit exclusively on the held-out validation split against binary match labels, evaluated with Expected Calibration Error (ECE) and Brier score. The API schema explicitly separates `similarity_score`, `calibrated_confidence`, and `calibration_target`.
- **Consequences**: Transparent, auditable scoring; prevents conflating geometric distance with hiring probability.

## ADR-004: Synthetic Data Transparency & ESCO/O*NET Taxonomy Alignment
- **Status**: Accepted
- **Context**: Real proprietary hiring-outcome datasets cannot be bundled in an open repository due to privacy and licensing constraints.
- **Decision**:
  1. Ship a curated, openly structured **ESCO/O*NET-aligned taxonomy** (`data/taxonomy/skills_taxonomy.json` and `occupations_taxonomy.json`) covering skill categories, aliases, prerequisite/transferable edges, and role families, clearly citing ESCO v1.1 / O*NET 28.x concepts as the reference ontology.
  2. Implement a **DatasetAdapter** interface (`ml/datasets/base.py`) so external licensed datasets (ESCO CSV exports, O*NET TSVs, public resume/job corpora) plug directly into the cleaning/validation/splitting pipeline.
  3. Implement a deterministic, parameterized **SyntheticTalentGenerator** (`ml/datasets/synthetic.py`) strictly tagged with `data_origin="synthetic"` across datasets, training manifests, model cards, and UI banners. Never claim synthetic metrics reflect real-world hiring accuracy.
- **Consequences**: Full end-to-end reproducibility without fabricating real-world hiring data.

## ADR-005: Local PyTorch CPU Wheel vs. CUDA Wheel on Development Host
- **Status**: Accepted
- **Context**: The development machine has 16.9 GB free on `D:` and 13.8 GB free on `C:`. A PyTorch CUDA wheel consumes ~4.5 GB unpacked, leaving tight margins for Node dependencies, Docker layers, and MLflow artifacts.
- **Decision**: Install PyTorch CPU locally inside `D:\talent-intelligence-platform\.venv` for development verification while implementing full device-agnostic PyTorch code (`cuda`/`mps`/`cpu`, AMP `torch.amp.autocast`, `GradScaler`, `pin_memory`) and shipping `infrastructure/docker/Dockerfile.gpu` + `docker-compose.gpu.yml` for GPU production deployments.
- **Consequences**: Fast, reliable local training and testing with guaranteed CPU compatibility; GPU acceleration verified via conditional tests and containerized CUDA targets.

## ADR-006: Database Portability for Tests vs. Production PostgreSQL
- **Status**: Accepted
- **Context**: Production uses PostgreSQL 16 with UUID primary keys, strict constraints, and Alembic migrations. Developers and CI runners may run fast unit/API tests without requiring a live PostgreSQL daemon.
- **Decision**: Use SQLAlchemy 2.x with a custom `GUID` type (native `UUID` on PostgreSQL, `CHAR(36)` on SQLite) and `JSONB`/`JSON` variant so the exact same ORM models, repositories, transactions, and Alembic migrations run against PostgreSQL in Docker/production and in-memory SQLite during fast local pytest runs, plus dedicated PostgreSQL migration/integration test support when `TEST_DATABASE_URL` points to Postgres.
- **Consequences**: Fast deterministic test execution (<10s) with full production PostgreSQL fidelity.

## ADR-007: Security-First Multi-Tenant Isolation & Prompt-Injection Defense
- **Status**: Accepted
- **Context**: Resumes and job descriptions are untrusted user-supplied content containing PII. Multi-tenant SaaS platforms suffer severe breaches when client-supplied `organization_id` values are trusted.
- **Decision**:
  1. Derive `organization_id` exclusively from the authenticated JWT / active verified `Membership` record — never from client request bodies or query parameters without RBAC verification.
  2. Hash passwords with **Argon2id** (`argon2-cffi`), issue short-lived HS256/RS256 JWT access tokens + rotating opaque/hashed refresh tokens stored in PostgreSQL with family revocation on reuse detection.
  3. Sanitize and isolate uploaded resume text (magic-byte + MIME + extension + size check, pluggable `MalwareScanner` interface, control-character stripping, structured deterministic parser + delimiter-isolated explanation templates immune to prompt injection).
  4. Redact candidate PII (email, phone, full resume text) from structured logs, Prometheus labels, and OpenTelemetry spans.
- **Consequences**: Defense-in-depth against IDOR, cross-tenant leakage, token replay, and log PII exposure.
