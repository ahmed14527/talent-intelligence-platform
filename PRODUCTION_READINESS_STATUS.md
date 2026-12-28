# Production Readiness Status

Date: 2026-12-28, baseline `f765219`. "Verified" means on this workstation, in Linux containers
where relevant. Overall: **not ready for production**.

| Requirement | Initial status | Current status | Implementation evidence | Test evidence | Outstanding work | External dependency |
|---|---|---|---|---|---|---|
| Session revocation, login throttling, client address | NOT_FIXED | FIXED_AND_VERIFIED | `backend/app/core/rate_limit.py`, `auth_service.py` | `test_production_hardening_security.py` | — | — |
| Tenant isolation and roles | FIXED_AND_VERIFIED | FIXED_AND_VERIFIED | `backend/app/api/deps.py`, `organization_service.py` | `test_f02_*`, PostgreSQL race tests | External penetration test | Independent tester |
| Password change, reset, MFA | NOT_FIXED | NOT_FIXED | — | — | Design and build | Email service |
| Upload validation and antivirus | IMPLEMENTED_NOT_FULLY_VERIFIED | FIXED_AND_VERIFIED | `ml/preprocessing/resume_parser.py`, `talent_service.py` | Unit tests; live EICAR and ClamAV outage | — | — |
| Refusal of template secrets | NOT_FIXED | FIXED_AND_VERIFIED | `config.py`, `ml/inference/server.py` | Unit tests; live production overlay | — | — |
| Dependency vulnerabilities | NOT_FIXED | IMPLEMENTED_NOT_FULLY_VERIFIED | `constraints.txt`, `frontend/package-lock.json` | npm audit clean; pip-audit reports 1 | Upgrade pillow when fixed | pillow release |
| Transaction and concurrency safety | NOT_FIXED | FIXED_AND_VERIFIED | Services, migration `0004` | `test_integration_postgres_redis.py` | — | — |
| Data retention enforcement | NOT_FIXED | NOT_FIXED | Setting stored, labelled as not enforced | — | Policy decision, then deletion job | Legal/privacy owner |
| Celery recovery | IMPLEMENTED_NOT_FULLY_VERIFIED | FIXED_AND_VERIFIED | `backend/app/workers/` | `scripts/verify_worker_recovery.py` | — | — |
| ML promotion governance | IMPLEMENTED_NOT_FULLY_VERIFIED | FIXED_AND_VERIFIED | `ml/registry/evidence.py`, `store.py` | `test_production_hardening_ml.py`, `test_f03_*` | — | — |
| Model quality on real data | NOT_VERIFIED | BLOCKED | All models `experimental` / `synthetic` | Registry test | Validation and fairness review | Consented real data, domain experts |
| Frontend workflows and permissions | NOT_FIXED | FIXED_AND_VERIFIED | `frontend/src/` | Vitest 25, Playwright 5 | — | — |
| English/Arabic and RTL | NOT_FIXED | IMPLEMENTED_NOT_FULLY_VERIFIED | `frontend/src/i18n/` | Completeness test, Arabic browser pass | Translate server-written text | Native-speaker review |
| Accessibility (WCAG 2.2 AA target) | NOT_FIXED | IMPLEMENTED_NOT_FULLY_VERIFIED | Shared components | axe, keyboard, 320 px tests | Manual audit | Accessibility specialist |
| Metrics and alert rules | NOT_FIXED | FIXED_AND_VERIFIED | `runtime_metrics.py`, `infrastructure/prometheus/` | Rules loaded, targets up, ClamAV alert went pending | — | — |
| Alert delivery | NOT_FIXED | NOT_FIXED | — | — | Add Alertmanager and receivers | On-call channel |
| Production Compose overlay | IMPLEMENTED_NOT_FULLY_VERIFIED | FIXED_AND_VERIFIED | `docker-compose.prod.yml` | Live start, E2E, browser tests | — | — |
| TLS and HSTS | NOT_VERIFIED | BLOCKED | `ENABLE_HSTS` switch | — | Terminate TLS in front of Nginx | Domain, certificate, host |
| Invitation email | NOT_FIXED | IMPLEMENTED_NOT_FULLY_VERIFIED | `backend/app/core/mailer.py` | Unit tests with a stub server | Test real delivery | SMTP provider |
| Backup and restore | NOT_FIXED | FIXED_AND_VERIFIED | `scripts/*.sh` | Live backup, restore, rejection tests | Schedule and encrypt | Off-site storage |
| CI pipeline | IMPLEMENTED_NOT_FULLY_VERIFIED | IMPLEMENTED_NOT_FULLY_VERIFIED | `.github/workflows/ci.yml` | Parsed; most steps run locally | First run on GitHub | GitHub Actions |
| GPU inference | FIXED_AND_VERIFIED | IMPLEMENTED_NOT_FULLY_VERIFIED | `Dockerfile.gpu` | Current code on older image matches CPU | Rebuild the image | Disk space |
| Load and capacity | IMPLEMENTED_NOT_FULLY_VERIFIED | NOT_VERIFIED | `scripts/locustfile.py` | 40 s runs, 0 errors | Sustained test at target volume | Production-like host, targets |
| Cloud deployment | NOT_APPLICABLE | BLOCKED | — | — | — | Hosting account and owner |
