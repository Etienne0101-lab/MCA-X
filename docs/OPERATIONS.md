# MCA-X Operations

## Install / run
No install step: Python 3.11+ only.
```bash
python3 -m mca_x seed                                   # demo data
MCA_X_API_KEYS="s3cret:admin:default" python3 -m mca_x serve --port 8765
# local dev only: MCA_X_DEV_MODE=1 python3 -m mca_x serve --seed
cp .env.example .env   # fill in keys/password/domain
./scripts/deploy.sh    # production: app + Postgres/pgvector + Caddy TLS
```
Full runbook: docs/DEPLOYMENT.md. Health: `GET /api/v1/health`
(liveness); readiness: `GET /api/v1/ready` (DB + embedding provider);
metrics: `GET /api/v1/metrics` and `/api/v1/metrics/prometheus`.

## Backup / restore
```bash
scripts/backup.sh        # pg_dump (compose) or SQLite online backup + sha256
scripts/restore.sh <backup.sql|backup.db>
python3 -m mca_x export tenant-export.json         # logical export (JSON, envelopes included)
```
Store backups encrypted and off-host; test restores on a schedule — an
untested backup is a hypothesis. SQLite backup/restore is tested
locally; the pg_dump path is exercised in CI.

## Update / rollback
1. Backup. 2. Pull new code / rebuild image (`docker compose build`).
3. Run tests (`python3 -m unittest discover -s tests`) and benchmark.
4. Restart; verify `/health` version + a reasoning query.
Rollback: restore the backup and the previous image/tag; the SQLite schema
is additive within 0.x (new tables/columns only), so older code reads newer
databases in the founding line — verify with the test suite before relying
on it.

## Scaling notes
SQLite profile is single-node (WAL, thread-safe serialized access; fine
for edge/personal). Production profile: Postgres + pgvector
(`database/postgres/001_init.sql` + `002_metadata_vectors.sql` — vector
column, envelope JSONB, HNSW + epistemic/temporal/provenance filter
indexes), same store interface, migrations auto-applied
(`python3 -m mca_x migrate`). Kubernetes manifests in `k8s/` are
optional; replicas >1 require the Postgres profile first. v0.1/v0.2
SQLite databases upgrade in place on open (envelope backfill,
idempotent).

## Observability
`/metrics` (request/error counts, per-route counts, avg latency, store
counts), retrieval traces (`GET /api/v1/traces/{id}`), audit log
(`GET /api/v1/audit`, admin). Structured external monitoring
(OpenTelemetry/Prometheus/Grafana) is an operator add-on; the founding
release exposes the endpoints such systems scrape.
