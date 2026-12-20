#!/bin/sh
# Copy only committed encrypted archives and their checksums to an operator-managed rclone remote.
set -eu

REMOTE=${BACKUP_REMOTE:?Set BACKUP_REMOTE, for example s3:bucket/prefix}
BACKUP_DIR=${BACKUP_DIR:-/backups}

upload() {
  rclone copy "$BACKUP_DIR" "$REMOTE" \
    --include '/rag-*.tar.gpg' --include '/rag-*.tar.gpg.sha256' --exclude '*' \
    --checksum --immutable --min-age 2m --create-empty-src-dirs
  # Verify every local encrypted generation still present off-site; remote retention may keep more.
  rclone check "$BACKUP_DIR" "$REMOTE" --one-way \
    --include '/rag-*.tar.gpg' --include '/rag-*.tar.gpg.sha256' --exclude '*'
}

[ "${1:-}" = loop ] || { upload; exit; }
while :; do
  upload
  sleep "${BACKUP_UPLOAD_INTERVAL_SECONDS:-900}"
done
