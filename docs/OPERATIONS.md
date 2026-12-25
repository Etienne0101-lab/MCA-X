# MCA-X Operations

## Install / run
No install step: Python 3.11+ only.
```bash
python3 -m mca_x seed                                   # demo data
MCA_X_API_KEYS="s3cret:admin:default" python3 -m mca_x serve --port 8765
# local dev: MCA_X_AUTH_DISABLED=1 python3 -m mca_x serve --seed
docker compose up --build                               # CPU profile
docker compose --profile postgres up --build            # + PostgreSQL/pgvector
docker compose --profile gpu up                         # GPU inference stub
```
Copy `.env.example` to `.env` for compose. Health: `GET /api/v1/health`;
readiness = health + counts; metrics: `GET /api/v1/metrics`.

## Backup / restore
```bash
scripts/backup.sh /secure/mca_x-$(date +%F).db     # consistent online backup + sha256
scripts/restore.sh /secure/mca_x-2026-12-25.db     # restore + re-init domains
python3 -m mca_x export tenant-export.json         # logical export (JSON)
```
Store backups encrypted and off-host; test restores on a schedule — an
untested backup is a hypothesis. Postgres profile: `pg_dump` the
`postgres` service volume the same way.

## Update / rollback
1. Backup. 2. Pull new code / rebuild image (`docker compose build`).
3. Run tests (`python3 -m unittest discover -s tests`) and benchmark.
4. Restart; verify `/health` version + a reasoning query.
Rollback: restore the backup and the previous image/tag; the SQLite schema
is additive within 0.x (new tables/columns only), so older code reads newer
databases in the founding line — verify with the test suite before relying
on it.

## Scaling notes
SQLite core is single-writer (fine for edge/single-node). For multi-writer
or large corpora, move to the Postgres + pgvector profile
(`database/postgres/001_init.sql`, HNSW index, optional RLS sketch) behind
the same API. Kubernetes manifests in `k8s/` are optional; replicas >1
require the Postgres profile first.

## Observability
`/metrics` (request/error counts, per-route counts, avg latency, store
counts), retrieval traces (`GET /api/v1/traces/{id}`), audit log
(`GET /api/v1/audit`, admin). Structured external monitoring
(OpenTelemetry/Prometheus/Grafana) is an operator add-on; the founding
release exposes the endpoints such systems scrape.
