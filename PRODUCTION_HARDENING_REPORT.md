# Production Hardening Report

Date: 2026-12-28. Baseline: `main` @ `f765219`. All work is uncommitted in the working tree.

**Verdict: `STRONG ENGINEERING BASELINE — PRODUCTION HARDENING IN PROGRESS`**

The application passed its tests, a live stack in its production configuration, and failure
drills. It is not ready for production: every model is trained on synthetic data only, account
recovery and retention enforcement do not exist, nobody receives alerts, and TLS, email, secrets
management and hosting have not been set up or tested. Status per requirement is in
`PRODUCTION_READINESS_STATUS.md`, raw results in `PRODUCTION_HARDENING_EVIDENCE.json`, and
operating instructions in `PRODUCTION_DEPLOYMENT_RUNBOOK.md`.

| Area | Assessment |
|---|---|
| Codebase engineering quality | Strong: lint, types, unit, integration and browser tests pass |
| Local integration verification | Done: PostgreSQL 16, Redis 7, Celery, remote inference, ClamAV |
| Local Linux runtime verification | Done in Linux containers on Docker Desktop, not on a Linux server |
| Security readiness | Known defects fixed and tested. No external penetration test |
| Data integrity readiness | Races, idempotency and restore tested. Retention setting not enforced |
| ML production readiness | **Not ready**: synthetic data only, all models `experimental` |
| External infrastructure readiness | **Not verified**: no TLS, SMTP, secret store, off-site backup or alert receiver |
| Overall production readiness | **Not ready** |

## What was wrong and what changed

### Security
| Problem (root cause) | Fix |
|---|---|
| Forged bearer tokens gave each request a new rate-limit identity | Limits use verified identity or the trusted client address; login is also limited per account |
| Forwarded headers let callers choose their client address | Nginx overwrites `X-Forwarded-For`; malformed or internal hops are ignored |
| Logging out with a rotated token left the live session valid; a removed member could resume an old session after being re-added | The whole session family is revoked in both cases |
| Login time revealed whether an account existed | A password check always runs |
| Staging and production could start with template secrets | Startup refuses placeholder or weak settings, including in the inference service |
| Validation errors could repeat submitted secrets; readiness and model APIs showed internal errors and paths | Sanitized |
| Checkpoints were loaded in a way that can execute pickled code | `weights_only=True` |
| Request bodies had no size limit; DOCX DOCTYPE checks could be bypassed | Streaming limit; the check covers all encodings |
| Known vulnerabilities in dependencies, including 53 MLflow findings | Upgraded and pinned in `constraints.txt`; one without a fix remains (see limitations) |

### Data integrity and backend
| Problem | Fix |
|---|---|
| Token refresh, member removal, role change and ownership transfer could race | Row locks with one outcome, tested with concurrent PostgreSQL sessions |
| A crashed request left its idempotency key blocked forever | Abandoned reservations can be reclaimed after 5 minutes |
| A result and its idempotent response were stored in separate transactions | One transaction |
| Resume files were orphaned after failed commits or replacement; anonymizing left personal data in recommendations and cached responses | Files follow the transaction, all copies are scrubbed, and a daily sweep removes orphans |
| `limit` on ranking reduced which candidates were scored, so good candidates could be missed | Up to 100 are scored, then truncated. The response reports scored and eligible counts |
| Several replicas could migrate at once | Advisory lock and a one-shot `migrate` service |

Migration `0004` only adds indexes and is reversible.

### Celery and Redis
- Transient failures retry with exponential backoff and jitter; permanent failures do not.
- Requests stuck in progress are marked failed. Scheduled jobs purge expired records.
- Redis outages degrade within bounded time instead of hanging.
- Delivery is **at least once**. Duplicates are prevented in the database, not by the queue.

### ML and MLOps
- Promotion now needs an evaluation report, fairness report and dataset card whose hashes match
  the exact checkpoint, plus a named approver.
- Registry changes are locked, so concurrent registrations no longer lose entries.
- Embedding cache keys cover every model input. Previously a changed profile could reuse an old
  embedding.
- Degree names are mapped to the levels used in training. Previously free text fell outside them.
- Drift is compared with the active model version and needs at least 30 samples.
- No model was trained or promoted. All nine registry entries remain `experimental` / `synthetic`.

### Frontend
- **"Add Member" could never work**: the backend had disabled that route. It is replaced by
  invitations, role changes, removal and ownership transfer, with a page for accepting invitations.
- A brief API outage or rate limit signed users out. Sessions now survive with a retry option.
- Cached data from one tenant could remain after switching accounts. The cache is now cleared.
- English and Arabic with right-to-left layout, keyboard-operable dialogs, menus and uploads,
  confirmation before destructive actions, controls shown by permission, and lazy-loaded pages.
- ML pages say that results are decision support; career paths are described as not being a
  probability of being hired.
- Browser testing found and fixed lost focus after closing dialogs and overflow on narrow screens.

### Observability, deployment and backup
- Metrics cover PostgreSQL, Redis, ClamAV, worker heartbeat, queue depth and oldest task age.
  17 alert rules and an extended Grafana dashboard use them. Metrics combine all API workers.
- Images are pinned and unprivileged where possible. The production overlay requires secrets,
  isolates internal services, limits resources and runs ClamAV.
- CI now covers integration services, dependency audit, configuration checks, images, E2E, browser
  tests and a restore drill.
- New `backup.sh`, `restore.sh` (new database only) and `verify_restore.sh`.
- MLflow 3 refuses directory stores by default. The code opts in so existing `mlruns` history
  stays readable. Its maintainers no longer develop that store; plan a move to a database.

## Test results

| Check | Result |
|---|---|
| Python tests | 129 passed; 1 CUDA test skipped on CPU |
| PostgreSQL and Redis integration | 9 passed |
| Ruff, Mypy (95 files) | Pass |
| TypeScript, ESLint, Vite build | Pass |
| Vitest | 25 passed |
| Playwright with real Chrome | 5 passed, including the multi-tab session test |
| Automated accessibility (axe) | No violations on 11 pages in English/light and Arabic/dark, plus login |
| npm audit | 0 known vulnerabilities |
| Production overlay, live | Healthy; E2E script and 3 browser journeys passed; EICAR test file rejected; uploads refused while ClamAV was down |
| Inference outage | Batch completed after recovery |
| Worker SIGKILL mid-task | Redelivered and completed with one result per candidate |
| Backup and restore | Counts and content hash identical; existing database refused; corrupt backup rejected |
| GPU (GTX 1650) | Current code on the older GPU image gave the same ranking order as CPU, largest score difference 0.0001 |

The worker drill used shortened timeouts (40 s redelivery instead of the default 180 s).

## Performance

Locust, 8 users, 40 seconds, through Nginx to one API process with remote CPU inference.

| Profile | Requests | Per second | Errors | P50 | P95 | P99 |
|---|---|---|---|---|---|---|
| Earlier result, original mix (2 API replicas) | 575 | 14.8 | 0 | 45 ms | 93 ms | 180 ms |
| This run, original mix (1 API process) | 545 | 13.8 | 0 | 45 ms | 100 ms | 180 ms |
| This run, with batches and pool ranking | 365 | 9.2 | 0 | 41 ms | 580 ms | 620 ms |

- The third row's P95 and P99 include 38 whole batch jobs, measured from submission to completion
  (P50 580 ms, P99 665 ms). Ranking alone was P95 120 ms.
- No duplicate results were found in the database. All 341 matching requests in the test database, including those from other tests,
  had completed.
- One resource sample mid-run: API 18% of a core and 336 MB; inference 1–8% and 284 MB.
- These are short runs on one workstation, and users pause between requests. They show no
  regression; they do **not** show production capacity.

## Limitations

**Product and security**
- No password change or reset, and no multi-factor sign-in.
- Access tokens stay valid until they expire (30 minutes) after logout, though membership is
  checked on each request. Tokens are kept in browser local storage.
- The per-account login limit lets an attacker temporarily block a known address from signing in.
- Registration reveals whether an email is already used.
- `data_retention_days` is stored but **not enforced**. The settings page says so.
- pillow 13.0.0 has CVE-2026-137940 (a crash in image arithmetic) with no fixed release. Only
  matplotlib uses it here, never on uploads. CI has a documented exception for this one ID.

**ML**
- Trained on synthetic data only. Real accuracy, fairness and usefulness are unknown.
- A ranking covers at most 100 candidates. The interface warns when some were not scored.
- Explanations written by the server are in English only.

**Not verified**
- The CI workflow has not run on GitHub.
- The GPU image definition changed but was not rebuilt, because disk space was insufficient.
- TLS, HSTS, real email delivery, alert delivery and any hosted environment.
- Long or high-volume load, and running several API hosts.
- Accessibility was checked with automated rules and keyboard tests, not with screen readers or
  disabled users. This is not a WCAG conformance claim. No OWASP compliance is claimed either.
- Arabic text has not been reviewed by a native-speaking editor.
