#!/bin/sh
# Backup MCA-X SQLite database (consistent online backup via CLI).
set -eu
DB="${MCA_X_DB:-mca_x.db}"
DEST="${1:-mca_x-backup-$(date +%Y%m%d%H%M%S).db}"
python3 -m mca_x --db "$DB" backup "$DEST"
echo "backup written: $DEST (store encrypted, off-host)"
