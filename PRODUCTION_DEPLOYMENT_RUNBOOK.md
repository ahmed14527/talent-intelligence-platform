# Production Deployment Runbook

Commands are for Bash on the server, in the repository root. This describes a single-host Docker
Compose deployment. It has been tested on a workstation, **not** on a real production host.

## Before real use

Do not use this for real hiring decisions until the open items in `PRODUCTION_READINESS_STATUS.md`
are closed. The models are experimental and trained on synthetic data.

You need: a Linux host with Docker Compose v2.24+, about 16 GB RAM and 40 GB disk, a domain with
TLS, an SMTP account, off-site backup storage and someone to receive alerts.

> **Upgrading an existing stack:** the frontend container moved from port 80 to 8080. Rebuild
> `backend` and `frontend` together with `up -d`. Restarting only Nginx on old images gives 502.

## 1. Configuration

```bash
umask 077
cat > .env.production <<EOF
POSTGRES_PASSWORD=$(openssl rand -hex 32)
JWT_SECRET_KEY=$(openssl rand -hex 48)
INFERENCE_SERVICE_SECRET=$(openssl rand -hex 48)
GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 24)
CORS_ORIGINS=https://tip.example.com
PUBLIC_BASE_URL=https://tip.example.com
TIP_IMAGE_TAG=2026-12-28
NGINX_HOST_PORT=8080
SMTP_HOST=smtp.example.com
SMTP_PORT=587
SMTP_USERNAME=
SMTP_PASSWORD=
SMTP_FROM=no-reply@example.com
SMTP_SECURITY=starttls
EOF

export COMPOSE_ENV_FILES=.env.production
export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml
```

- Startup fails if a required secret is missing or still a template value.
- Keep the originals in a secret manager. Never commit this file.
- Without SMTP, invitations are created but nobody receives them: production never returns the
  invitation token through the API.
- Put a TLS proxy or load balancer in front of Nginx and block direct access to Nginx. Set
  `ENABLE_HSTS=true` only once HTTPS works. Nginx replaces `X-Forwarded-For` with the address that
  connected to it. Behind a proxy, configure Nginx's `real_ip` for that proxy, otherwise all users
  share one rate limit.
- `models_store/` must contain the model registry. It is not in Git.

## 2. First start

```bash
docker compose build backend frontend
docker compose up -d --wait --wait-timeout 300
docker compose ps -a          # "migrate" exits with 0; the rest are up
```

The `migrate` service creates or upgrades the schema before the API starts. ClamAV downloads
signatures at first start, which can take several minutes. Uploads are refused until it is ready.

Create the first account in the browser. To allow someone to promote models:

```bash
docker compose exec backend python scripts/bootstrap_platform_admin.py \
  --email admin@example.com --action grant --reason "Initial administrator"
```

## 3. Check the deployment

```bash
curl -fsS https://tip.example.com/ready                                   # "ready": true
curl -s -o /dev/null -w '%{http_code}\n' https://tip.example.com/docs     # 404
docker compose exec prometheus wget -qO- http://localhost:9090/api/v1/targets | grep -o '"health":"[a-z]*"'
```

Then sign in, add a candidate, upload a resume, create a job and score a match. `/ready` stays
healthy when only ClamAV is down, so also check `tip_clamav_up`.

`scripts/verify_docker_compose_e2e.py` and the Playwright tests create data. Use them on staging
only. `scripts/verify_worker_recovery.py` stops containers: never run it on a shared system.

## 4. Backup

```bash
scripts/backup.sh /secure/backups
scripts/verify_restore.sh /secure/backups/tip-<timestamp>
```

The drill restores into a throwaway container and touches nothing else. Run a backup daily and a
drill at least monthly. Backups contain personal data: encrypt them, store them off the host, and
delete them according to your retention policy. They do **not** include `models_store/`, `mlruns/`
or secrets, so back those up separately.

## 5. Restore

`restore.sh` only writes to a new database and refuses an existing one.

```bash
docker compose stop celery-worker celery-beat nginx
scripts/restore.sh /secure/backups/tip-<timestamp> tip_restored --with-uploads
echo "POSTGRES_DB=tip_restored" >> .env.production
docker compose up -d --wait
```

Check the data before opening access. Keep the old database until the incident is closed. After
restoring, repeat any erasure requests made since the backup, because the restore brings that data
back.

## 6. Upgrade and rollback

```bash
scripts/backup.sh /secure/backups
# set a new TIP_IMAGE_TAG in .env.production, then
docker compose build backend frontend
docker compose up -d --wait --wait-timeout 300
```

To roll back, check out the previous release, restore the previous `TIP_IMAGE_TAG`, and run
`docker compose up -d --wait`. If that release predates a migration, first downgrade with the
**new** image, for example to undo `0004`:

```bash
docker compose run --rm migrate alembic -c backend/alembic.ini downgrade -1
```

Going back past this hardening release also changes the frontend port. Always switch the
configuration files and images together.

## 7. Monitoring

Grafana listens on the host's loopback only:

```bash
ssh -L 3001:127.0.0.1:3001 user@host     # then open http://127.0.0.1:3001
```

**No alert is delivered to anyone yet.** Rules are evaluated in Prometheus only. Add Alertmanager
with a receiver, and an external uptime check, before going live.

## 8. Incidents

| Alert or symptom | Effect | Action |
|---|---|---|
| `BackendDown`, `HighAPIErrorRate` | API failing | `docker compose logs --tail 200 backend`; roll back if it follows a release |
| `PostgresUnreachable`, `DatabasePoolSaturated` | API unavailable or slow | Check disk space and `docker compose logs postgres` |
| `RedisUnreachable` | Limits and batch jobs affected | `docker compose restart redis`; unfinished batches are redelivered or marked failed |
| `InferenceServiceDown`, `MLInferenceFailures` | Matching returns 503; batches retry | `docker compose restart ml-inference` |
| `CeleryWorkerStalled`, `CeleryQueueBacklog`, `CeleryOldestTaskTooOld` | Batches delayed | `docker compose up -d --no-deps celery-worker`. Lost tasks are redelivered after about 3 minutes |
| `ClamAVUnreachable` | Uploads refused by design | Check memory and `docker compose logs clamav`. Do not disable scanning |
| `PredictionDistributionDriftCritical` | Scores shifted | Stop relying on scores and investigate the data |
| `HostDiskLow` | Risk of database failure | Free space or extend the disk |

**Leaked secret:** replace the value and run `docker compose up -d`. A new `JWT_SECRET_KEY` makes
all access tokens invalid immediately. If accounts may be compromised, also revoke refresh tokens:

```bash
docker compose exec postgres sh -c \
  'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "UPDATE refresh_tokens SET revoked_at = now() WHERE revoked_at IS NULL"'
```

To change the database password, run `ALTER USER` in PostgreSQL first, because the variable applies
only when the volume is first created.
