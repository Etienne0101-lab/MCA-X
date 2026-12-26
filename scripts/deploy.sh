#!/usr/bin/env bash
# One-command MCA-X deployment: preflight + compose up + health wait.
# Requires: docker with compose plugin, .env filled in (see .env.example),
# DNS for MCA_X_DOMAIN pointing at this host (for automatic TLS).
set -euo pipefail
cd "$(dirname "$0")/.."
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

fail() { echo "DEPLOY PREFLIGHT FAILED: $*" >&2; exit 1; }
if [ "$DRY_RUN" = "0" ]; then
  command -v docker >/dev/null || fail "docker not found — install Docker Engine first (docs/DEPLOYMENT.md)"
  docker compose version >/dev/null 2>&1 || fail "docker compose plugin not found"
else
  echo "dry-run: docker checks skipped (preflight only, nothing started)"
fi
[ -f .env ] || fail ".env missing — cp .env.example .env and fill it in"
set -a; . ./.env; set +a
[ -n "${MCA_X_API_KEYS:-}" ] || fail "MCA_X_API_KEYS is empty (auth is fail-closed)"
case "${MCA_X_API_KEYS}" in *replace-with*) fail "MCA_X_API_KEYS still has the placeholder value";; esac
[ -n "${POSTGRES_PASSWORD:-}" ] || fail "POSTGRES_PASSWORD is empty"
case "${POSTGRES_PASSWORD}" in *replace-with*) fail "POSTGRES_PASSWORD still has the placeholder value";; esac
[ -n "${MCA_X_DOMAIN:-}" ] || fail "MCA_X_DOMAIN is empty (set your domain, or :80 for plain HTTP)"
if [ "${MCA_X_DEV_MODE:-}" = "1" ]; then
  fail "MCA_X_DEV_MODE=1 disables authentication — remove it for production"
fi
echo "preflight ok: domain=${MCA_X_DOMAIN} (TLS via Caddy unless :80/localhost)"
if [ "$DRY_RUN" = "1" ]; then
  echo "dry-run ok: would run: docker compose up -d --build"
  echo "then wait for GET /api/v1/ready; rollback: docker compose down (volumes preserved)"
  exit 0
fi

docker compose up -d --build

echo "waiting for app health..."
for i in $(seq 1 60); do
  if docker compose exec -T app python3 -c \
      "import urllib.request,json; print(json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/v1/ready', timeout=4))['status'])" \
      2>/dev/null | grep -q ready; then
    echo "MCA-X is ready."
    docker compose ps
    echo "API: https://${MCA_X_DOMAIN}/api/v1/health (or http if MCA_X_DOMAIN=:80/localhost)"
    echo "First steps: ingest (POST /api/v1/ingest or CLI), see docs/DEPLOYMENT.md"
    exit 0
  fi
  sleep 2
done
echo "app did not become ready in 120s; recent logs:" >&2
docker compose logs --tail=50 app postgres >&2
exit 1
