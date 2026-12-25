#!/usr/bin/env bash
# Restore MCA-X from a backup made by scripts/backup.sh.
# Usage: scripts/restore.sh <backup.sql|backup.db>
# Postgres: restores into the compose postgres service (app stopped first).
# SQLite: replaces MCA_X_DB file. Verify afterwards: GET /api/v1/ready.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
SRC="${1:?usage: restore.sh <backup.sql|backup.db>}"
[ -f "$SRC" ] || { echo "restore source not found: $SRC" >&2; exit 1; }
case "$SRC" in
  *.sql)
    echo "stopping app, restoring postgres from $SRC ..."
    docker compose stop app
    docker compose exec -T postgres psql -U "${POSTGRES_USER:-mca_x}" \
      -d "${POSTGRES_DB:-mca_x}" -v ON_ERROR_STOP=1 < "$SRC"
    docker compose start app
    echo "restored; verify: curl https://\${MCA_X_DOMAIN}/api/v1/ready"
    ;;
  *.db)
    DB="${MCA_X_DB:-mca_x.db}"
    python3 -m mca_x --db "$DB" restore "$SRC"
    echo "restored $SRC -> $DB; verify with GET /api/v1/ready"
    ;;
  *) echo "unknown backup type: $SRC (expected .sql or .db)" >&2; exit 1;;
esac
