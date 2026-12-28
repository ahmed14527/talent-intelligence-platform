#!/usr/bin/env bash
# Back up PostgreSQL and uploaded resumes from a running Compose stack. Read-only for the stack.
#
#   scripts/backup.sh [output-directory]          (default: ./backups)
#
# COMPOSE_PROJECT_NAME and COMPOSE_FILE select the stack, as for any docker compose command.
# Backups contain personal data: store them encrypted, off this host, with restricted access.
# shellcheck disable=SC2016  # single quotes are deliberate: variables expand in the container
set -euo pipefail
umask 077
export MSYS_NO_PATHCONV=1  # Git Bash on Windows would rewrite container paths

out_root="${1:-./backups}"
name="tip-$(date -u +%Y%m%dT%H%M%SZ)"
tmp="$out_root/.$name.partial"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT

dc() { docker compose "$@"; }
in_db() { dc exec -T postgres sh -c "$1"; }

echo "Dumping database..."
in_db 'pg_dump --format=custom --no-owner --no-privileges -U "$POSTGRES_USER" -d "$POSTGRES_DB"' >"$tmp/database.dump"
# A dump cut short by a broken pipe is only detected by reading it back
in_db 'cat >/tmp/verify.dump && pg_restore --list /tmp/verify.dump >/dev/null; rc=$?; rm -f /tmp/verify.dump; exit $rc' <"$tmp/database.dump"

# Files are taken after the database, so every file the dump references exists unless its
# candidate was erased in between. Extra files are removed later by the orphan sweep.
echo "Archiving uploads..."
dc exec -T backend tar -C /app/artifacts/uploads -cf - . >"$tmp/uploads.tar"
tar -tf - <"$tmp/uploads.tar" >/dev/null  # stdin: GNU tar reads "C:/..." as a remote host

in_db 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT version_num FROM alembic_version"' >"$tmp/schema_revision"
(cd "$tmp" && sha256sum database.dump uploads.tar schema_revision >SHA256SUMS)

mv "$tmp" "$out_root/$name"
trap - EXIT
echo "Backup complete: $out_root/$name"
