#!/bin/sh
# Restore a backup archive into an ISOLATED empty PostgreSQL database and media volume.
set -eu

ARCHIVE=${1:?usage: /restore.sh /backups/rag-TIMESTAMP.tar.gpg}
MEDIA_DIR=${MEDIA_DIR:-/media}
WORK=${RESTORE_WORK_DIR:-/tmp}/rag-restore-$$
ALLOW_NONEMPTY=${RESTORE_ALLOW_NONEMPTY:-false}
umask 077
cleanup() { rc=$?; rm -rf "$WORK"; exit "$rc"; }
trap cleanup EXIT INT TERM
mkdir -p "$WORK"

case "$ARCHIVE" in
  /*) ;;
  *) ARCHIVE="$(pwd)/$ARCHIVE" ;;
esac
[ -f "$ARCHIVE" ] || { echo "archive not found: $ARCHIVE" >&2; exit 1; }
if [ -f "$ARCHIVE.sha256" ]; then
  (cd "$(dirname "$ARCHIVE")" && sha256sum -c "$(basename "$ARCHIVE").sha256")
fi

case "$ARCHIVE" in
  *.tar.gpg)
    if [ -n "${BACKUP_GPG_PRIVATE_KEY_BASE64:-}" ]; then
      printf '%s' "$BACKUP_GPG_PRIVATE_KEY_BASE64" | base64 -d | gpg --batch --import
    elif [ -n "${BACKUP_GPG_PRIVATE_KEY_FILE:-}" ]; then
      gpg --batch --import "$BACKUP_GPG_PRIVATE_KEY_FILE"
    fi
    if [ -n "${BACKUP_GPG_PASSPHRASE_FILE:-}" ]; then
      gpg --batch --yes --pinentry-mode loopback \
        --passphrase-file "$BACKUP_GPG_PASSPHRASE_FILE" \
        --output "$WORK/payload.tar" --decrypt "$ARCHIVE"
    else
      gpg --batch --yes --output "$WORK/payload.tar" --decrypt "$ARCHIVE"
    fi
    ;;
  *.tar)
    [ "${RESTORE_ALLOW_UNENCRYPTED:-false}" = true ] || {
      echo "Refusing an unencrypted archive without RESTORE_ALLOW_UNENCRYPTED=true" >&2; exit 2;
    }
    cp "$ARCHIVE" "$WORK/payload.tar"
    ;;
  *) echo "archive must end in .tar.gpg or .tar" >&2; exit 2 ;;
esac

if tar -tf "$WORK/payload.tar" | grep -E '(^/|(^|/)\.\.(/|$))'; then
  echo "unsafe path in backup archive" >&2
  exit 1
fi
mkdir "$WORK/payload"
tar -C "$WORK/payload" -xf "$WORK/payload.tar"
for f in database.dump media.tar.gz migrations.txt manifest.json; do
  [ -f "$WORK/payload/$f" ] || { echo "archive is missing $f" >&2; exit 1; }
done
DB_SHA=$(sha256sum "$WORK/payload/database.dump" | awk '{print $1}')
MEDIA_SHA=$(sha256sum "$WORK/payload/media.tar.gz" | awk '{print $1}')
grep -F "\"file\": \"database.dump\", \"format\": \"postgresql-custom\"" \
  "$WORK/payload/manifest.json" | grep -F "\"sha256\": \"$DB_SHA\"" >/dev/null
grep -F "\"file\": \"media.tar.gz\", \"format\": \"tar.gz\"" \
  "$WORK/payload/manifest.json" | grep -F "\"sha256\": \"$MEDIA_SHA\"" >/dev/null

TABLES=$(psql -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" -At \
  -c "SELECT count(*) FROM information_schema.tables WHERE table_schema NOT IN ('pg_catalog', 'information_schema')")
if { [ "$TABLES" -gt 0 ] || [ -n "$(find "$MEDIA_DIR" -mindepth 1 -print -quit)" ]; } \
  && [ "$ALLOW_NONEMPTY" != true ]; then
  echo "Refusing a non-empty database/media target. Use fresh isolated resources; RESTORE_ALLOW_NONEMPTY=true is destructive." >&2
  exit 2
fi

if [ "$TABLES" -gt 0 ]; then
  pg_restore -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" \
    --clean --if-exists "$WORK/payload/database.dump"
else
  pg_restore -h "${PGHOST:-db}" -U "${PGUSER:-rag}" -d "${PGDATABASE:-rag}" \
    "$WORK/payload/database.dump"
fi
tar -C "$MEDIA_DIR" -xzf "$WORK/payload/media.tar.gz"
printf 'restore complete. Run: python manage.py verify_restore --require-documents\n'
