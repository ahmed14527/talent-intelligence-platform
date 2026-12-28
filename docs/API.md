# REST API Reference (`/api/v1`)

Interactive OpenAPI documentation is automatically served at `/docs` (Swagger UI) and `/redoc`.

## Conventions
- **Authentication**: `Authorization: Bearer <access_token>` on all protected routes.
- **Tenant Isolation**: Organization context is derived exclusively from the verified JWT and active DB `Membership` row. Client-supplied tenant IDs are never trusted.
- **Pagination**: List endpoints accept `limit` (default `20`, max `100`) and `offset` (default `0`). Unbounded queries are prohibited.
- **Idempotency**: Supply `Idempotency-Key: <unique-key>` on `POST /api/v1/matching/score` and `POST /api/v1/matching/batch`. Reusing a key with an identical body replays the original response; reusing a key with a different payload returns `409 Conflict`.
- **Optimistic Concurrency**: `PATCH /api/v1/candidates/{id}` and `PATCH /api/v1/jobs/{id}` accept `expected_version` and return `409 Conflict` on concurrent update mismatch.

## Endpoint Catalog

### Health & Observability
| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (verifies DB connectivity & loaded matching model) |
| `GET` | `/metrics` | Prometheus text exposition metrics (PII-free) |

### Authentication
| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/auth/register` | Create user, organization, owner membership, and token pair |
| `POST` | `/api/v1/auth/login` | Authenticate with Argon2id and return JWT + refresh token |
| `POST` | `/api/v1/auth/refresh` | Rotate refresh token (revokes entire token family on reuse attack) |
| `POST` | `/api/v1/auth/logout` | Revoke active refresh token |
| `GET` | `/api/v1/auth/me` | Return authenticated user, tenant, role, and granted permissions |

### Candidates
| Method | Path | Permission | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/candidates` | `candidates:write` | Create candidate with ESCO/O*NET skill normalization |
| `GET` | `/api/v1/candidates` | `candidates:read` | Paginated list with `search` & `min_experience` filters |
| `GET` | `/api/v1/candidates/{id}` | `candidates:read` | Get candidate profile (tenant-scoped) |
| `PATCH` | `/api/v1/candidates/{id}` | `candidates:write` | Partial update with optional `expected_version` |
| `POST` | `/api/v1/candidates/{id}/resume` | `candidates:write` | Safe upload (`.pdf`/`.docx`/`.txt`), magic-byte + malware scan + prompt-injection-safe parser |
| `DELETE` | `/api/v1/candidates/{id}` | `candidates:delete` | Privacy anonymization (`hard_delete=false`) or permanent deletion (`hard_delete=true`) |

### Jobs
| Method | Path | Permission | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/jobs` | `jobs:write` | Create job with required & preferred skill requirements |
| `GET` | `/api/v1/jobs` | `jobs:read` | Paginated list with `search` & `status` filters |
| `GET` | `/api/v1/jobs/{id}` | `jobs:read` | Get job detail |
| `PATCH` | `/api/v1/jobs/{id}` | `jobs:write` | Partial update with optional `expected_version` |

### Matching, Ranking & Recommendations
| Method | Path | Permission | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/matching/score` | `matching:run` | Single candidate-job semantic match (Model A + Platt calibration + explanation) |
| `POST` | `/api/v1/matching/batch` | `matching:run` | Batch matching (up to 50 candidates; supports `async_execution: true` via Celery) |
| `GET` | `/api/v1/matching` | `candidates:read` | Paginated matching result history |
| `GET` | `/api/v1/matching/{id}` | `candidates:read` | Poll async/sync matching request status and results |
| `POST` | `/api/v1/ranking/jobs/{job_id}` | `ranking:run` | Rank up to 100 candidates using Model B LTR + gradient feature attributions |
| `POST` | `/api/v1/recommendations/skill-gaps` | `recommendations:run` | Skill gap & ESCO/O*NET transferable skill analysis (Model C) |
| `POST` | `/api/v1/recommendations/career-path` | `recommendations:run` | Multi-label career path recommendations (Model D; explicitly non-hiring-probability) |

### ML Operations & Organizations
| Method | Path | Permission | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/ml/models` | `ml:read` | List registered model versions with SHA-256 checksums & metrics |
| `GET` | `/api/v1/ml/models/{version}` | `ml:read` | Get model detail & training history (`matching:v1` or `v1`) |
| `POST` | `/api/v1/ml/models/promote` | `ml:manage` | Promote staging model version to production |
| `GET` | `/api/v1/ml/experiments` | `ml:read` | Training runs, hyperparameters, dataset lineage, epoch histories |
| `GET` | `/api/v1/ml/metrics` | `ml:read` | Latency P50/P95/P99, invocation counts, live PSI/KS drift report |
| `GET` | `/api/v1/ml/health` | `ml:read` | Loaded model status, device, GPU memory, embedding cache stats |
| `GET` | `/api/v1/organizations/overview` | Auth | Tenant KPI overview & data-origin flags |
| `GET/PATCH` | `/api/v1/organizations/current` | `org:manage` | Organization retention policy & settings |
| `GET/POST` | `/api/v1/organizations/members` | `members:manage` | List/add RBAC tenant members |
| `GET` | `/api/v1/organizations/audit-events` | `audit:read` | Security & operational audit log |
