# Database Design & Migrations

## Overview
The platform uses a normalized **PostgreSQL 16** relational schema managed by **SQLAlchemy 2.x** and **Alembic** (`backend/alembic/`). All primary keys are **UUIDs** (`GUID` type mapping to native `UUID` on PostgreSQL and `CHAR(36)` on SQLite for fast local tests).

## Entity-Relationship Diagram

```mermaid
erDiagram
    ORGANIZATIONS ||--o{ MEMBERSHIPS : has
    USERS ||--o{ MEMBERSHIPS : belongs_to
    USERS ||--o{ REFRESH_TOKENS : owns
    ORGANIZATIONS ||--o{ CANDIDATES : isolates
    CANDIDATES ||--o{ CANDIDATE_SKILLS : possesses
    CANDIDATES ||--o{ CANDIDATE_EXPERIENCES : worked
    CANDIDATES ||--o{ CANDIDATE_EDUCATION : studied
    ORGANIZATIONS ||--o{ JOBS : owns
    JOBS ||--o{ JOB_REQUIREMENTS : specifies
    ORGANIZATIONS ||--o{ MATCHING_REQUESTS : initiates
    MATCHING_REQUESTS ||--o{ MATCHING_RESULTS : produces
    JOBS ||--o{ RANKING_RESULTS : ranks
    CANDIDATES ||--o{ RECOMMENDATIONS : receives
    TRAINING_RUNS ||--o{ MODEL_VERSIONS : registers
    ORGANIZATIONS ||--o{ INFERENCE_LOGS : logs
    ORGANIZATIONS ||--o{ AUDIT_EVENTS : audits
    ORGANIZATIONS ||--o{ IDEMPOTENCY_KEYS : deduplicates
```

## Key Integrity & Safety Guarantees
- **Tenant Isolation**: Every tenant-owned table includes a non-null indexed `organization_id` foreign key to `organizations.id`. Every repository query filters explicitly by `organization_id`.
- **Check Constraints**:
  - `candidates.years_experience >= 0`
  - `jobs.min_experience_years >= 0`, `status IN ('draft', 'open', 'paused', 'closed')`
  - `job_requirements.requirement_type IN ('required', 'preferred')`, `weight > 0 AND weight <= 5.0`
  - `matching_results.calibrated_confidence BETWEEN 0.0 AND 1.0`
  - `memberships.role IN ('owner', 'admin', 'recruiter', 'ml_engineer', 'viewer')`
  - `organizations.data_retention_days >= 30`
- **Unique Constraints**:
  - `users.email`, `organizations.slug`, `(user_id, organization_id)` on `memberships`
  - `(candidate_id, normalized_name)` on `candidate_skills`
  - `(job_id, normalized_skill)` on `job_requirements`
  - `(organization_id, key, endpoint)` on `idempotency_keys`
  - `(model_name, version)` on `model_versions`
- **Concurrency & N+1 Protection**:
  - Optimistic concurrency control (`version` integer column) on `candidates` and `jobs`.
  - Eager `selectinload(...)` on child relations (`skills`, `experiences`, `education`, `requirements`) eliminates N+1 queries.

## Running Migrations
```bash
# Upgrade to latest schema
alembic -c backend/alembic.ini upgrade head

# Rollback one revision
alembic -c backend/alembic.ini downgrade -1

# Generate a new migration after ORM changes
alembic -c backend/alembic.ini revision --autogenerate -m "describe_change"
```
