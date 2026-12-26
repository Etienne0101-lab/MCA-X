# MCA-X deployment runbook (v0.12.0)

MCA-X is a deployable service, not a simulation: fail-closed auth,
structured logging, health/readiness, Prometheus metrics, real ingestion,
real embedding/LLM provider adapters, a Postgres+pgvector backend, and a
one-command Docker deployment with automatic TLS. This runbook is honest
about which steps are yours (host, domain, keys) — nobody can provision
those for you.

## Stephen runbook — exact sequence (v0.12.0)

Everything below marked **STEPHEN-ONLY** needs your accounts/host/keys;
Muse does not sign up, spend, or enter secret values. Secret *names*
are listed; values go only into `.env` on your host, never chat/repo.

### 1. Paste the final CI workflow (STEPHEN-ONLY, one paste)
Open https://github.com/Etienne0101-lab/MCA-X/edit/main/.github/workflows/mca-x-ci.yml
replace the whole file with `ci/mca-x-ci.yml` from this release, commit.
Jobs: tests 3.11/3.12, docker build+run+compose render+deploy
dry-run, postgres migrations 001-005 + integration + pg_dump drill,
android APK, native parity. Watch for the failure-email watch to
report; silence is not proof of green.

### 2. Choose a host (STEPHEN-ONLY signup)
| Option | Sizing | Cost class | Notes |
|---|---|---|---|
| Oracle Cloud Always Free ARM | 4 OCPU / 24 GB | $0 | Multi-arch Python image; capacity varies by region |
| VPS (Hetzner/DigitalOcean/Linode class) | 2 vCPU / 4 GB | low monthly | Simplest; compose limits app+postgres to 2 CPU/2 GB each |
| Existing machine | 2 CPU / 4 GB free | $0 | Needs ports 80/443 reachable for TLS |
Install Docker Engine + compose plugin on the host.

### 3. Domain / DNS (STEPHEN-ONLY)
Point an A record (and AAAA if IPv6) for your domain at the host IP;
open inbound 80/443. No domain: `MCA_X_DOMAIN=:80` plain HTTP,
private network only.

### 4. Configure .env on the host (STEPHEN-ONLY values)
```bash
git clone https://github.com/Etienne0101-lab/MCA-X && cd MCA-X
cp .env.example .env
python3 -m mca_x create-key --role admin   # -> MCA_X_API_KEYS value
python3 -m mca_x create-key --role reader  # optional second key
```
Fill in `.env`: `MCA_X_API_KEYS`, `MCA_X_DOMAIN`,
`POSTGRES_PASSWORD` (long random). Provider keys (names only here):
`NVIDIA_API_KEY` (Nemotron default) and/or `MINIMAX_API_KEY`
(fallback) from those providers' consoles; embeddings
`MCA_X_EMBEDDING_BASE_URL` + `MCA_X_EMBEDDING_MODEL` +
`MCA_X_EMBEDDING_API_KEY` from your embedding provider, or local
Ollama/llama.cpp/vLLM. No Gemma anywhere. `MXMF_PROFILE=BALANCED`
is the ranked default (unified neural-arith + immune dictionary;
ARCHIVAL stays lzma per superiority gate).

### 5. Dry-run, then deploy
```bash
bash scripts/deploy.sh --dry-run   # preflight only, starts nothing
./scripts/deploy.sh                # build + up + ready wait
```

### 6. Verify checklist
```bash
curl -s https://YOUR_DOMAIN/api/v1/health
curl -s https://YOUR_DOMAIN/api/v1/ready
curl -s -X POST https://YOUR_DOMAIN/api/v1/ingest \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"url":"https://example.org","domain_id":"general_knowledge"}'
curl -s -X POST https://YOUR_DOMAIN/api/v1/reasoning/query \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"query":"What does the example domain page say?"}'
curl -s https://YOUR_DOMAIN/api/v1/metrics/prometheus -H "X-API-Key: $KEY"
python3 -m mca_x.mxmf.benchmark --codec-parity   # on host, optional
```

### 7. Rollback
```bash
docker compose down                 # stop; volumes preserved
git checkout <previous-release>     # prior code
./scripts/deploy.sh                 # rebuild + up
./scripts/restore.sh <backup>       # only if schema/data must revert
```
Migrations are additive (001-005); backups via `./scripts/backup.sh`
store encrypted, off-host, and test restores.

## What you need (operator-supplied)

| Item | Why | Notes |
|---|---|---|
| A host | runs Docker | Any VPS (Hetzner/DigitalOcean/Linode 2 vCPU/4 GB is plenty), Oracle Cloud **Always Free** ARM VM (4 OCPU/24 GB — image is multi-arch Python), or any container host |
| A domain name | automatic HTTPS | DNS A/AAAA → host IP. Without one, use `MCA_X_DOMAIN=:80` (plain HTTP, private network only) |
| API keys you generate | client auth | `python3 -m mca_x create-key --role admin` |
| (Optional) LLM provider key | generative answers | NVIDIA Nemotron (default) / MiniMax (fallback). Without one: labelled extractive fallback |
| (Optional) Embedding endpoint | production semantic search | Hosted `/embeddings`, Ollama, llama.cpp server, vLLM, or local sentence-transformers extra. Without one: hashing fallback, surfaced in `/ready` as `production_semantic: false` |

No other account, spend, or proprietary service is required. The core is
zero-dependency Python; Docker image adds only psycopg + pypdf extras.

## One-command production deployment (Docker + Postgres + Caddy TLS)

```bash
git clone https://github.com/Etienne0101-lab/MCA-X && cd MCA-X
cp .env.example .env
python3 -m mca_x create-key --role admin   # paste into MCA_X_API_KEYS
# edit .env: MCA_X_DOMAIN=your.domain, POSTGRES_PASSWORD=<long random>,
#            provider keys if you have them
./scripts/deploy.sh
```

`deploy.sh` preflights (docker present, `.env` filled, no placeholders,
dev mode off), builds, starts app + pgvector Postgres + Caddy, and waits
for `/api/v1/ready`. Caddy obtains/renews Let's Encrypt certificates
automatically once DNS resolves to the host and ports 80/443 are open.

Verify:

```bash
curl -s https://your.domain/api/v1/health
curl -s https://your.domain/api/v1/ready
curl -s -X POST https://your.domain/api/v1/ingest \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"url":"https://example.org","domain_id":"general_knowledge"}'
curl -s -X POST https://your.domain/api/v1/reasoning/query \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"query":"What does the example domain page say?"}'
```

## Profiles and honest scaling limits

- **Production profile (compose default):** app + PostgreSQL/pgvector +
  Caddy. Metadata-filtered vector search runs in SQL (HNSW index +
  epistemic/temporal/provenance filter indexes). One app process
  serializes DB access per process (thread-safe lock); scale reads by
  running more app replicas behind Caddy — Postgres is the shared state.
- **Single-node SQLite profile:** run the image (or bare Python) alone
  with `MCA_X_DB` on a volume, no `DATABASE_URL`. WAL mode, thread-safe,
  proven under a 16-client load smoke (400 requests, 0 errors,
  p50 115 ms / p95 196 ms / ~105 req/s, RSS ~35 MB, dev VM
  v0.12.0, rate limit raised for measurement; default
  240/min/IP returns 429 by design). Labelled single-node: one writer process, no
  horizontal scaling. Right for personal/edge deployments.
- Retrieval scans candidate records in-process with a BM25 index cache
  and a 300-candidate rerank prefilter; measured p50 ~105 ms/query on a
  5,183-document real corpus (BEIR SciFact, hashing embeddings, dev VM).
  Very large corpora (>~100k records/tenant) want the Postgres profile
  and provider embeddings; that regime is not yet benchmarked — stated,
  not hidden.

## Configuration (env only; see `.env.example` for the complete list)

- Auth: `MCA_X_API_KEYS="key:role:tenant,..."` (roles reader/writer/
  admin, keys ≥12 chars). **Fail-closed:** no keys and no dev mode →
  server refuses to start. `MCA_X_DEV_MODE=1` disables auth for local
  development only and is loudly logged + reported by `/health`.
- Hardening: `MCA_X_RATE_LIMIT_PER_MIN` (default 240/IP),
  `MCA_X_MAX_BODY_BYTES` (1 MB), `MCA_X_REQUEST_TIMEOUT_SECS`,
  `MCA_X_CORS_ORIGINS` (allowlist, empty = none). Security headers on
  every response; structured JSON logs to stderr.
- Database: `DATABASE_URL=postgresql://...` selects Postgres+pgvector
  (migrations 001+002 auto-apply; `python3 -m mca_x migrate` to run
  explicitly). Unset → SQLite at `MCA_X_DB`.
- Inference: `NVIDIA_API_KEY` (Nemotron 3.5 Lightning default),
  `MINIMAX_API_KEY` (MiniMax M3.1 Flash fallback), `LLAMACPP_BASE_URL`,
  or `MCA_X_LLM_BASE_URL`/`MCA_X_LLM_API_KEY` for any OpenAI-compatible
  endpoint. **No Gemma models anywhere** — hard-excluded at the router.
  Streaming: `POST /api/v1/inference/generate` with `"stream": true`
  (SSE delta events, then done/error).
- Embeddings: `MCA_X_EMBEDDING_BASE_URL` + `MCA_X_EMBEDDING_MODEL`
  (+ `MCA_X_EMBEDDING_API_KEY`, `MCA_X_EMBEDDING_DIM`,
  `MCA_X_EMBEDDING_BATCH`) for hosted/Ollama/llama.cpp/vLLM, or
  `MCA_X_EMBEDDING_LOCAL_MODEL` with the `local-embeddings` extra.
  Hashing embeddings are the explicit dev/offline fallback only.

## Ingestion (real data in)

```bash
python3 -m mca_x ingest ./docs --domain scientific_research
python3 -m mca_x ingest https://example.org/page --domain general_knowledge
python3 -m mca_x ingest report.pdf        # needs the pdf extra (in image)
# or via API: POST /api/v1/ingest {url|text|path(admin only)}
```

txt/md/html/json/csv (+PDF extra), paragraph-aware chunking with
overlap, content-hash dedup (re-ingesting identical content is a no-op),
incremental re-ingest supersedes old chunks temporally with the envelope
updated, provenance (`source_uri`, `retrieved_at`, document/chunk
hashes) on every chunk. Epistemic status is explicit, default
`OBSERVED` with source — ingestion **never** auto-verifies.

## Backup / restore / rollback

```bash
./scripts/backup.sh            # pg_dump (compose) or SQLite online backup + sha256
./scripts/restore.sh <file>    # .sql -> Postgres, .db -> SQLite
```

Store backups encrypted and off-host; test restores. Rollback: keep the
previous image tag / git revision; `docker compose up -d --build` after
checking out the prior release, restore the matching backup if the
schema changed (migrations are additive; envelope backfill is
idempotent). SQLite v0.1/v0.2 databases upgrade in place on open.

## Monitoring

- `GET /api/v1/health` — liveness. `GET /api/v1/ready` — DB + embedding
  provider state (503 if DB down). Point container/orchestrator probes
  and uptime checks at these.
- `GET /api/v1/metrics/prometheus` — request/error/latency/table counts
  for Prometheus scraping (admin key). `GET /api/v1/metrics` — JSON.
- Logs: structured JSON (request, status, latency, trace id) on stderr;
  compose rotates them (10 MB × 5).
- Audit: `GET /api/v1/audit`; retrieval traces `GET /api/v1/traces/{id}`.

## Evaluation on your corpus

```bash
python3 scripts/fetch_beir.py scifact /tmp/eval-data   # real public IR data, eval-time only
python3 -m mca_x evaluate --corpus /tmp/eval-data/scifact/corpus.jsonl \
  --queries /tmp/eval-data/scifact/queries.jsonl \
  --qrels /tmp/eval-data/scifact/qrels/test.tsv
```

Same harness accepts your own BEIR-format corpus/queries/qrels. See
docs/BENCHMARKS.md for measured real-data numbers and licences.

## CI

`ci/mca-x-ci.yml` must be copied to `.github/workflows/mca-x-ci.yml`
(the push connector cannot write workflow files). It runs: unit tests
(3.11/3.12) + benchmarks + server smoke + fail-closed check; Docker
build-and-run smoke with production-extras assertions and GPU compose
rendering validation; Postgres/pgvector integration tests (incl. MXMF
fabric parity) + pg_dump drill; Android debug APK build. Docker/APK
proofs therefore run in CI; Postgres is also proven locally against
real PostgreSQL 16.2 — see docs/VERIFICATION.md for the exact split.

## GPU inference profile

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
  --profile gpu up -d
```

Host prerequisites (operator/hardware): NVIDIA GPU with current driver
(`nvidia-smi` works) and NVIDIA Container Toolkit configured for Docker.
Verify: `docker run --rm --gpus all
nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`. The profile runs a
pinned Ollama image with an NVIDIA device reservation, a one-shot
model-pull init service (`OLLAMA_CHAT_MODEL`, default `llama3.1:8b`;
`OLLAMA_EMBED_MODEL`, default `nomic-embed-text` — no Gemma, policy),
healthchecks, and wires MCA-X to it via `MCA_X_LLM_BASE_URL` /
`MCA_X_EMBEDDING_BASE_URL` (OpenAI-compatible). MCA-X itself is CPU
code; the GPU serves local LLM + embeddings. CI validates that both
compose files render; GPU execution needs your host.

## MXMF Memory Fabric (v0.5.0)

- Profile via `MXMF_PROFILE` (RESPONSIVENESS/BALANCED/DENSITY/
  LOW-POWER-EDGE/ARCHIVAL). Segments live beside the SQLite DB
  (`<db>.mxmf-segments/`) — include that directory in backups alongside
  the DB file; objects reference segments by id, both are required.
- Optional codecs: the production Docker image installs the
  `production` extras (openzl, zstd, encryption, postgres, pdf) by
  default. Bare-metal: `pip install 'mca-x[openzl]'` (format-aware,
  BSD), `pip install 'mca-x[zstd]'`. Absent codecs are reported
  unavailable and policy falls back honestly; historical objects keep
  codec name+version+params. Neural-arith unified v9 is the BALANCED/DENSITY bytes default
  (native accelerator built into the image; honest zlib/lzma
  fallback recorded if native is absent) with the immune-memory
  dictionary enabled in fabric profiles; ARCHIVAL stays lzma
  until the superiority gate passes broadly (v0.12.0 ranking).
- Encryption at rest: `pip install 'mca-x[encryption]'`,
  `MXMF_ENCRYPT=1`, `MXMF_ENCRYPTION_KEY=<Fernet key>` (env only,
  fail-closed). Losing the key loses encrypted segments — back it up
  in your secret manager, never in the repo.
- Postgres profile: MXMF fabric runs on Postgres with full parity
  (segments as BYTEA rows; migrations 003-005 applied by the runner).
  Same endpoints/CLI on both profiles.
- Rollback: `MemoryFabric.rollback()` drops `mxmf_*` tables (canonical
  records untouched); on Postgres it also clears the 003 migration
  record so re-init reapplies. Segment files retained for forensics.
- Monitoring: Prometheus `mca_x_mxmf_*` series; alert on
  `mca_x_mxmf_integrity_failures > 0`.
