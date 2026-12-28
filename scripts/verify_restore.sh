#!/usr/bin/env bash
# Restore drill: load a backup into a throwaway PostgreSQL container, compare it with the
# checksums and expected structure, then remove the container. Touches no existing database.
#
#   scripts/verify_restore.sh <backup-directory>
set -euo pipefail
export MSYS_NO_PATHCONV=1

backup="${1:?usage: scripts/verify_restore.sh <backup-directory>}"
container="tip-restore-drill-$$"
(cd "$backup" && sha256sum --check --quiet SHA256SUMS)

trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$container" --network none -e POSTGRES_HOST_AUTH_METHOD=trust \
  --tmpfs /var/lib/postgresql/data postgres:16-alpine >/dev/null
# The image restarts once after init; only the final server listens on TCP
for _ in $(seq 60); do
  docker exec "$container" pg_isready -q -h 127.0.0.1 -U postgres && break
  sleep 1
done
docker exec "$container" pg_isready -q -h 127.0.0.1 -U postgres

docker exec "$container" createdb -U postgres drill
docker exec -i "$container" pg_restore --exit-on-error --single-transaction --no-owner \
  --no-privileges -U postgres -d drill <"$backup/database.dump"

sql() { docker exec "$container" psql -At -U postgres -d drill -c "$1"; }
[[ "$(sql 'SELECT version_num FROM alembic_version')" == "$(cat "$backup/schema_revision")" ]]
echo "Restored tables and row counts:"
sql "SELECT format('SELECT %L, count(*) FROM %I', tablename, tablename) FROM pg_tables WHERE schemaname = 'public' ORDER BY 1" |
  while IFS= read -r query; do docker exec "$container" psql -At -F ' ' -U postgres -d drill -c "$query" </dev/null; done
archived="$(tar -tf - <"$backup/uploads.tar")"  # stdin: GNU tar reads "C:/..." as a remote host
missing=0
while IFS= read -r path; do
  [[ -z "$path" ]] && continue
  file="$(basename "$(dirname "$path")")/$(basename "$path")"
  grep -qxF "./$file" <<<"$archived" || { echo "Missing upload: $file" >&2; missing=1; }
done < <(sql 'SELECT resume_storage_path FROM candidates WHERE resume_storage_path IS NOT NULL')
[[ "$missing" == 0 ]] || { echo "Restore drill FAILED: uploads are incomplete" >&2; exit 1; }
echo "Restore drill PASSED"
