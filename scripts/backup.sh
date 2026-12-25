#!/usr/bin/env bash
# Backup MCA-X. Postgres (DATABASE_URL set): pg_dump via compose.
# SQLite: consistent online backup via CLI + sha256.
# Usage: scripts/backup.sh [dest]   (store encrypted, off-host)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
DEST="${1:-mca_x-backup-$(date +%Y%m%d%H%M%S)}"
if [ -n "${DATABASE_URL:-}" ] || docker compose ps postgres >/dev/null 2>&1; then
  OUT="${DEST%.sql}.sql"
  docker compose exec -T postgres pg_dump -U "${POSTGRES_USER:-mca_x}" \
    -d "${POSTGRES_DB:-mca_x}" > "$OUT"
  echo "postgres backup written: $OUT"
  sha256sum "$OUT" || shasum -a 256 "$OUT"
else
  DB="${MCA_X_DB:-mca_x.db}"
  python3 -m mca_x --db "$DB" backup "${DEST%.db}.db"
  echo "sqlite backup written: ${DEST%.db}.db (store encrypted, off-host)"
fi
