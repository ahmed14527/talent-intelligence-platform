#!/usr/bin/env bash
# Restore a backup into a NEW database of a running Compose stack. Never overwrites data:
# it refuses to run if the target database already exists.
#
#   scripts/restore.sh <backup-directory> <new-database-name> [--with-uploads]
#
# Afterwards, point POSTGRES_DB at the new database and recreate the app containers (see the
# runbook). --with-uploads adds missing resume files and never replaces existing ones.
# shellcheck disable=SC2016  # single quotes are deliberate: variables expand in the container
set -euo pipefail
export MSYS_NO_PATHCONV=1

if [[ $# -lt 2 ]]; then
  sed -n '2,9p' "$0" >&2
  exit 2
fi
backup="$1"
target="$2"
with_uploads="${3:-}"
[[ "$target" =~ ^[a-z_][a-z0-9_]{0,62}$ ]] || { echo "Invalid database name: $target" >&2; exit 2; }

(cd "$backup" && sha256sum --check --quiet SHA256SUMS) || { echo "Backup is corrupt" >&2; exit 1; }

dc() { docker compose "$@"; }
in_db() { dc exec -T -e TARGET="$target" postgres sh -c "$1"; }

exists="$(in_db 'psql -At -U "$POSTGRES_USER" -d postgres -c "SELECT 1 FROM pg_database WHERE datname = '"'"'$TARGET'"'"'"' </dev/null)"
[[ -z "$exists" ]] || { echo "Database '$target' already exists; refusing to overwrite it" >&2; exit 1; }

echo "Restoring into new database '$target'..."
in_db 'createdb -U "$POSTGRES_USER" "$TARGET"' </dev/null
if ! in_db 'pg_restore --exit-on-error --single-transaction --no-owner --no-privileges -U "$POSTGRES_USER" -d "$TARGET"' <"$backup/database.dump"; then
  in_db 'dropdb -U "$POSTGRES_USER" "$TARGET"' </dev/null
  echo "Restore failed; the partial database was removed" >&2
  exit 1
fi

restored="$(in_db 'psql -At -U "$POSTGRES_USER" -d "$TARGET" -c "SELECT version_num FROM alembic_version"' </dev/null)"
[[ "$restored" == "$(cat "$backup/schema_revision")" ]] || { echo "Schema revision mismatch" >&2; exit 1; }

if [[ "$with_uploads" == "--with-uploads" ]]; then
  echo "Restoring missing upload files..."
  dc exec -T backend tar -C /app/artifacts/uploads --skip-old-files -xf - <"$backup/uploads.tar"
fi
echo "Restore complete: database '$target' at revision $restored"
