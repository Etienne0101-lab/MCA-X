# MCA-X Repository Audit & MXMF Integration Assessment (MXMF-0)

> **Superseded in part by v0.5.0 build-out** (2026-12-25): KVTC algorithm
> components, neural arithmetic coding, Postgres MXMF backend, GPU profile,
> Android app and routing gate are now implemented — see
> docs/IMPLEMENTATION_LOG.md §v0.5.0. This audit is retained as the
> dated v0.4.0 record it was.

Verified from source at v0.3.0 (remote `7e874c28`, 58 files), not from
documentation claims. Baseline before MXMF changes: **127 tests, 124 pass
locally, 3 Postgres integration CI-gated**; BEIR SciFact real-corpus
P@5 0.133 vs 0.020 plain dense, recall 0.612 vs 0.096, ctx tokens 278
vs 1,868, plain dense faster (p50 ~85 vs ~105 ms).

## Component inventory (actual)

| Area | Implementation | Notes |
|---|---|---|
| Core | Python 3.11+ stdlib only, zero hard dependencies | optional extras: postgres, pdf, local-embeddings (+ MXMF: zstd, openzl, encryption) |
| Store | `mca_x/store.py` SQLite (WAL, serialized connection), `pgstore.py` Postgres+pgvector | domains, records, embeddings (envelope rows), entities, hyperedges+members, tensors, audit, traces |
| Memory model | typed records, 6 dimensions, epistemic enum, provenance, temporal validity, versioning, layers 0–5, contradiction/consolidation | `envelope.py`: integrity-hashed MetadataEnvelope on every representation |
| Embeddings | hashing Euclidean + Poincaré (lexical baseline), OpenAI-compat adapter, sentence-transformers extra | spaces versioned; incompatible comparison refused |
| Retrieval | deterministic domain classification, hybrid BM25+semantic, structured rerank, hypergraph expansion into ranking, compact cited context, traces | `retrieval.py`, `orchestrator.py` (unsupported-conclusion guard) |
| Reasoning/inference | orchestrator plan→retrieve→evidence→inference→validate→INFERRED-only write; model registry, Nemotron default / MiniMax fallback / Gemma hard-excluded, extractive labelled fallback, SSE | gateway does **not** own remote model KV cache |
| API | stdlib ThreadingHTTPServer, fail-closed hashed-key auth, RBAC, tenant isolation, rate limit, CORS allowlist, security headers, /health vs /ready, Prometheus metrics, OpenAPI | TLS at Caddy in compose profile |
| Ingestion | files/dirs/URLs, chunking, dedup, temporal supersede, never auto-VERIFIED | PDF via extra |
| Deployment | Dockerfile (non-root, healthcheck), compose app+pgvector+Caddy, deploy.sh, backup/restore, k8s manifest, CI (test/docker/postgres) | VM has no docker/psql: those proofs are CI-gated |
| Experimental | tensors, HDC/VSA, learned routing (off by default), edge client module | labelled in docs/VERIFICATION.md |

## Data flow / memory lifecycle

Ingest/API → domain validation (invalid states rejected pre-commit) →
record + envelope-carrying embedding rows (atomic) → retrieval
(domain-gated, metadata-filtered, hypergraph-expanded, reranked) →
compact cited context → inference adapter → guarded answer → optional
INFERRED memory write. Consolidation decays/archives preserving
provenance; supersession marks temporal validity; stale/tampered
vectors are excluded and flagged.

## MXMF integration points (chosen)

1. **Beneath records, beside embeddings**: additive `mxmf_*` tables in
   the same SQLite DB + filesystem content-addressable segments.
   Canonical records/vectors are never modified or replaced.
2. **Envelope reuse**: `MemoryObject` extends `envelope.py` verbatim —
   epistemic/temporal/provenance carried through compression/tiering.
3. **API/CLI additive**: `/api/v1/mxmf/*`, `mca-x mxmf …`; existing
   routes, schemas and behaviours unchanged (regression-tested).
4. **Postgres**: DDL in `database/postgres/003_mxmf.sql`; the pg fabric
   backend is a documented next milestone — MXMF endpoints on the
   Postgres profile return a clear error rather than simulating.
5. **Rollback**: drop `mxmf_*` tables; records intact (tested).

## Dependency & licence assessment

| Technology | Finding (verified 2026-12-25) | Decision |
|---|---|---|
| OpenZL (Meta) | BSD licence; Python wheel `openzl` 0.3.0 installs and round-trips structured JSON exactly in a venv (needs numpy); not present in base env | optional extra `mca-x[openzl]`, capability-detected, honest fallback |
| TurboQuant (arXiv:2504.19874) | paper only; **no official implementation**; community implementations exist, not production-validated | TurboQuant-**style** research adapter (random rotation + scalar quantization), labelled, derivatives only, quality-gated |
| KVTC (arXiv:2511.01815) | NVIDIA transform coding: PCA calibration + DP bit allocation + entropy coding; needs model-side KV access (PyTorch/CUDA) | unavailable here; local KV cache-boundary infrastructure shipped and labelled not-KVTC |
| ZipLLM / BitX | tensor-level dedup + XOR-delta lossless; search verifies arXiv:2505.06252 / ds2-lab/ZipLLM — the commission's 2511.11561 id could not be verified | ZipLLM-**principle** artifact repository, labelled; byte-exact reconstruction |
| Neural arithmetic coding (LMCompress/FineZip class) | needs pinned model/tokenizer/numerics for deterministic decode; lifecycle cost unproven vs zstd/lzma | experimental interface only, disabled by default, no fake implementation |
| zstandard | BSD-3-Clause; system `/usr/bin/zstd` present, python module absent | adapter via extra or system binary, capability-detected |
| cryptography (Fernet) | Apache-2.0/BSD; absent in base env | optional extra; encryption fail-closed if requested but unavailable; never custom crypto |
| stdlib zlib/gzip/bz2/lzma | always available | proven lossless baseline codecs |

## Risk register

- **Lossy creep**: mitigated by policy engine (exact fidelity can never
  receive a lossy codec; canonical objects never stored lossily) + tests.
- **Cross-tenant leakage via dedup/dictionaries**: tenant-scoped segment
  ids, per-object independent encoding, no shared dictionaries (tested).
- **Corruption**: content-hash verification on every get; corrupted
  segments detected and refused, canonical records untouched (tested).
- **Interrupted migration**: new segment written first, row swap atomic;
  fault-injection tested.
- **Codec disappearance**: name+version+params persisted per segment;
  missing decoder = explicit error, object preserved.
- **SQLite scale**: single-node profile; >~100k objects/tenant
  unbenchmarked; Postgres DDL shipped, backend next milestone.
- **Quantization quality**: recall@k gates auto-disable failing
  profiles; canonical vectors always retained.
- **Predictive prefetch waste**: hard budget + auto-disable on poor
  measured hit rate (tested).
