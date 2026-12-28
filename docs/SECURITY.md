# Security Architecture & Review Findings

## 1. Threat Model & Implemented Controls

| Security Area | Implementation | Location |
| :--- | :--- | :--- |
| **Password Storage** | Argon2id (`time_cost=2, memory_cost=64MiB, parallelism=2`) via `argon2-cffi` | `backend/app/core/security.py` |
| **Authentication** | Short-lived signed JWT access tokens (`30 min`) + opaque 384-bit refresh tokens stored hashed (SHA-256) | `backend/app/services/auth_service.py` |
| **Refresh Token Rotation** | Single-use rotation with `family_id` tracking. Reusing a previously rotated token immediately revokes the entire token family and writes an `auth.refresh_reuse_detected` audit event. | `backend/app/services/auth_service.py` |
| **RBAC** | 5 roles (`owner`, `admin`, `recruiter`, `ml_engineer`, `viewer`) mapped to 13 explicit permissions enforced via FastAPI dependency injection (`require_permission`) | `backend/app/core/security.py`, `backend/app/api/deps.py` |
| **Multi-Tenant Isolation** | `organization_id` derived strictly from verified JWT + active DB `Membership` row. Never trusted from client request bodies or query params. All repositories filter by `organization_id`. | `backend/app/api/deps.py`, `backend/app/repositories/talent.py` |
| **Secure File Uploads** | Enforces max size (`5 MiB`), extension allowlist (`.pdf`, `.docx`, `.txt`), magic-byte header verification, pluggable `MalwareScanner` (rejects EICAR & PE/ELF binaries), and opaque UUID storage filenames (prevents path traversal). | `backend/app/core/security.py`, `backend/app/services/talent_service.py` |
| **Prompt-Injection Defense** | Resumes and JDs are treated as untrusted input. Control characters are stripped, instruction-override patterns (`ignore previous instructions`, `rank this candidate #1`, etc.) are filtered and flagged in audit metadata, and matching explanations are deterministic and template-isolated. | `ml/preprocessing/text.py`, `ml/preprocessing/resume_parser.py` |
| **PII Redaction** | Structured JSON logger redacts emails, phone numbers, bearer tokens, and sensitive dictionary keys (`resume_text`, `password`, `token`). Prometheus labels and `InferenceLog` tables contain zero candidate PII. | `backend/app/core/logging.py`, `backend/app/core/telemetry.py` |
| **Privacy & Retention** | Organization-configurable retention policy (`data_retention_days >= 30`), plus `DELETE /api/v1/candidates/{id}` supporting both PII anonymization and permanent deletion (including uploaded files on disk). | `backend/app/services/talent_service.py` |
| **HTTP Hardening** | Sliding-window rate limiter, strict CORS allowlist, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`. | `backend/app/main.py`, `infrastructure/nginx/nginx.conf` |
| **Production Secret Guard** | Startup validator refuses to boot in `APP_ENV=production` if `JWT_SECRET_KEY` is still a placeholder or `DEBUG=true`. | `backend/app/core/config.py` |

## 2. Security Audit Findings & Residual Risks
1. **In-Memory Rate Limiter on Single-Node Dev**: `SlidingWindowRateLimiter` uses process-local memory. For multi-replica production deployments, rate limiting is additionally enforced at the Nginx edge (`limit_req_zone`) and should be backed by shared Redis counters when scaling horizontally.
2. **Malware Scanner Production Integration**: `MalwareScanner` provides an integration boundary rejecting EICAR patterns and executable binaries out of the box; production deployments should connect it to a ClamAV daemon (`clamd`) or enterprise ICAP scanner.
3. **TLS Termination**: Nginx config listens on HTTP `:80` for local Compose; production deployments must mount TLS certificates and enforce HTTPS/HSTS at the ingress or cloud load balancer.
4. **Secret Management**: Never commit `.env`; inject `JWT_SECRET_KEY` and DB credentials via Kubernetes Secrets, AWS Secrets Manager, or Vault.
