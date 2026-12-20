#!/bin/sh
# Atomic PostgreSQL + media backups. `backup.sh` runs once; `backup.sh loop` runs daily at 02:00 UTC.
# GPG public-key encryption is mandatory unless BACKUP_ALLOW_UNENCRYPTED=true (development only).
set -eu

if [ "${1:-}" = loop ]; then
  while :; do
    now=$(date -u +%s)
    next=$((now - now % 86400 + 7200))
    [ "$next" -le "$now" ] && next=$((next + 86400))
    sleep $((next - now))
    # A fresh shell keeps `||` from disabling errexit inside dump and owns its EXIT trap.
    sh "$0" scheduled || echo "scheduled backup failed" >&2
  done
fi

BACKUP_DIR=${BACKUP_DIR:-/backups}
MEDIA_DIR=${MEDIA_DIR:-/media}
RETAIN=${BACKUP_RETENTION_COUNT:-14}
MODE=${BACKUP_MODE:-online}
STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
WORK=
SUCCEEDED=0

mkdir -p "$BACKUP_DIR"
umask 077

record_status() {
  # psql variable quoting keeps values out of SQL syntax. Status failure must not hide the original.
  psql -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" \
    -v ON_ERROR_STOP=1 -v status="$1" -v started="$STARTED" \
    -v artifact="${ARTIFACT:-}" -v bytes="${BYTES:-0}" -v sha="${SHA256:-}" -v error="${2:-}" <<'SQL'
INSERT INTO documents_backupstatus
  (id, status, started_at, completed_at, last_success_at, artifact, bytes, sha256, error)
VALUES
  (1, :'status', :'started'::timestamptz, now(),
   CASE WHEN :'status' = 'success' THEN now() ELSE NULL END,
   :'artifact', :'bytes'::bigint, :'sha', :'error')
ON CONFLICT (id) DO UPDATE SET
  status = EXCLUDED.status,
  started_at = EXCLUDED.started_at,
  completed_at = EXCLUDED.completed_at,
  last_success_at = CASE WHEN EXCLUDED.status = 'success'
    THEN EXCLUDED.last_success_at ELSE documents_backupstatus.last_success_at END,
  artifact = CASE WHEN EXCLUDED.status = 'success'
    THEN EXCLUDED.artifact ELSE documents_backupstatus.artifact END,
  bytes = CASE WHEN EXCLUDED.status = 'success'
    THEN EXCLUDED.bytes ELSE documents_backupstatus.bytes END,
  sha256 = CASE WHEN EXCLUDED.status = 'success'
    THEN EXCLUDED.sha256 ELSE documents_backupstatus.sha256 END,
  error = EXCLUDED.error;
SQL
}

cleanup() {
  rc=$?
  [ -z "$WORK" ] || rm -rf "$WORK"
  if [ "$SUCCEEDED" -ne 1 ] && [ "$rc" -ne 0 ]; then
    echo "backup failed; see the command error above" >&2
    record_status failed "backup command failed; inspect backup container logs" >&2 || true
  fi
}
trap cleanup EXIT INT TERM

dump() {
  [ "$MODE" = online ] || [ "$MODE" = quiesced ] || {
    echo "BACKUP_MODE must be online or quiesced" >&2; return 2;
  }
  [ "$RETAIN" -ge 1 ] 2>/dev/null || { echo "BACKUP_RETENTION_COUNT must be >= 1" >&2; return 2; }
  [ -d "$MEDIA_DIR" ] || { echo "media directory $MEDIA_DIR is missing" >&2; return 1; }

  STAMP=$(date -u +%Y%m%dT%H%M%SZ)
  WORK="$BACKUP_DIR/.work-$STAMP-$$"
  mkdir -p "$WORK"
  pg_dump -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" -Fc \
    -f "$WORK/database.dump"
  tar -C "$MEDIA_DIR" -czf "$WORK/media.tar.gz" .
  psql -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" -At \
    -c 'SELECT app || chr(46) || name FROM django_migrations ORDER BY app, name' \
    > "$WORK/migrations.txt"

  DB_SHA=$(sha256sum "$WORK/database.dump" | awk '{print $1}')
  MEDIA_SHA=$(sha256sum "$WORK/media.tar.gz" | awk '{print $1}')
  DB_BYTES=$(stat -c %s "$WORK/database.dump")
  MEDIA_BYTES=$(stat -c %s "$WORK/media.tar.gz")
  cat > "$WORK/manifest.json" <<EOF
{
  "format_version": 1,
  "created_at": "$STARTED",
  "mode": "$MODE",
  "database": {"file": "database.dump", "format": "postgresql-custom", "bytes": $DB_BYTES, "sha256": "$DB_SHA"},
  "media": {"file": "media.tar.gz", "format": "tar.gz", "bytes": $MEDIA_BYTES, "sha256": "$MEDIA_SHA"},
  "migrations": "migrations.txt"
}
EOF
  tar -C "$WORK" -cf "$WORK/payload.tar" \
    database.dump media.tar.gz migrations.txt manifest.json

  if [ -n "${BACKUP_GPG_RECIPIENT:-}" ]; then
    if [ -n "${BACKUP_GPG_PUBLIC_KEY_BASE64:-}" ]; then
      printf '%s' "$BACKUP_GPG_PUBLIC_KEY_BASE64" | base64 -d | gpg --batch --import
    elif [ -n "${BACKUP_GPG_PUBLIC_KEY_FILE:-}" ]; then
      gpg --batch --import "$BACKUP_GPG_PUBLIC_KEY_FILE"
    fi
    gpg --batch --list-keys "$BACKUP_GPG_RECIPIENT" >/dev/null
    ARTIFACT="rag-$STAMP.tar.gpg"
    gpg --batch --yes --trust-model always --recipient "$BACKUP_GPG_RECIPIENT" \
      --output "$BACKUP_DIR/.$ARTIFACT.tmp" --encrypt "$WORK/payload.tar"
  elif [ "${BACKUP_ALLOW_UNENCRYPTED:-false}" = true ]; then
    ARTIFACT="rag-$STAMP.tar"
    cp "$WORK/payload.tar" "$BACKUP_DIR/.$ARTIFACT.tmp"
    echo "WARNING: creating an explicitly unencrypted backup; do not ship it off-site" >&2
  else
    echo "Set BACKUP_GPG_RECIPIENT, or explicitly allow local development backups with BACKUP_ALLOW_UNENCRYPTED=true" >&2
    return 2
  fi

  [ -s "$BACKUP_DIR/.$ARTIFACT.tmp" ] || { echo "Missing or empty backup" >&2; return 1; }
  mv "$BACKUP_DIR/.$ARTIFACT.tmp" "$BACKUP_DIR/$ARTIFACT"
  (cd "$BACKUP_DIR" && sha256sum "$ARTIFACT" > ".$ARTIFACT.sha256.tmp")
  mv "$BACKUP_DIR/.$ARTIFACT.sha256.tmp" "$BACKUP_DIR/$ARTIFACT.sha256"
  BYTES=$(stat -c %s "$BACKUP_DIR/$ARTIFACT")
  SHA256=$(sha256sum "$BACKUP_DIR/$ARTIFACT" | awk '{print $1}')
  export ARTIFACT BYTES SHA256

  # Remove complete old generations, never the archive just committed.
  find "$BACKUP_DIR" -maxdepth 1 -type f \( -name 'rag-*.tar' -o -name 'rag-*.tar.gpg' \) \
    -printf '%T@ %p\n' | sort -rn | tail -n +$((RETAIN + 1)) | cut -d' ' -f2- \
    | while IFS= read -r old; do rm -f "$old" "$old.sha256"; done
  record_status success ""
  SUCCEEDED=1
  printf 'backup complete: %s (%s bytes, sha256 %s, mode %s)\n' \
    "$BACKUP_DIR/$ARTIFACT" "$BYTES" "$SHA256" "$MODE"
}

exec 9>"$BACKUP_DIR/.backup.lock"
if ! flock -n 9; then
  [ "${1:-}" = scheduled ] && exit 0
  echo "another backup is already running" >&2
  exit 1
fi
dump
