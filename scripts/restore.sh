#!/bin/sh
# Restore MCA-X SQLite database from a backup file.
set -eu
DB="${MCA_X_DB:-mca_x.db}"
SRC="${1:?usage: restore.sh <backup.db>}"
python3 -m mca_x --db "$DB" restore "$SRC"
python3 -m mca_x --db "$DB" init
echo "restored $SRC -> $DB; verify with: curl localhost:8765/api/v1/health"
