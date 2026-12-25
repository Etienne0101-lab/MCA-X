# Changelog

## 0.4.0 — MCA-X Memory Fabric (MXMF) (2026-12-25)
- Native memory fabric beneath MCA-X (additive mxmf_* tables + filesystem
  content-addressable segments; rollback tested; existing APIs/records
  unchanged). Source-verified audit: docs/MXMF_AUDIT.md.
- MemoryObject schema extending the metadata envelope; codec registry +
  CCO policy (identity/zlib/gzip/bz2/lzma/structured-json columnar/
  delta/zstd/openzl-optional/vector-quant); exact fidelity can never
  receive a lossy codec; canonical objects never stored lossily.
- ACMM explainable priority scoring + logical tiers T0-T4, selective
  segment retrieval (manifest search decompresses nothing), atomic tier
  migration, integrity verification, tenant-isolated compression,
  optional Fernet encryption (fail-closed).
- Consolidation: exact dedup, MinHash near-dup report-only, semantic
  grouping, INFERRED summary derivatives, reversible archival.
- Specialized: TurboQuant-style vector derivatives with recall quality
  gates (not official TurboQuant), local KV cache-boundary infra (not
  KVTC), ZipLLM-principle model artifact repository (byte-exact),
  neural archival experimental/disabled. OpenZL real via optional extra
  (wheel 0.3.0 venv-verified), capability-detected.
- Predictive prefetch (budgeted, auto-disable), hardware detection,
  deployment profiles incl. LOW-POWER-EDGE, Prometheus MXMF metrics,
  /api/v1/mxmf/* endpoints, mca-x mxmf CLI, Postgres DDL 003.
- Benchmark on real repo docs corpus (12 docs/63KB): lzma 2.96x,
  structured-json 2.69x, vector recall@10 0.997@4x / 0.915@8x, CMD per
  profile; honest unavailable/experimental labelling throughout.
- 155 tests (152 local pass, 3 Postgres CI-gated); 28 new MXMF tests.

## 0.3.0 — Metadata-carrying vectors + real-world deployable (2026-12-25)
- MetadataEnvelope on every representation: epistemic status, temporal
  validity/supersession, provenance with append-only derivation chain,
  domain/entities/relationships, layer/importance/ACL, schema+record
  version, content hash, embedding space, integrity metadata_hash.
- Dedicated embeddings table (SQLite + Postgres/pgvector 002): vector +
  envelope JSON + indexed filter columns; both Euclidean and Poincaré
  spaces; idempotent migration/backfill for v0.1/v0.2 databases (legacy
  vectors preserved exactly).
- Lifecycle sync atomic with record writes; stale/tampered vectors
  excluded from search and flagged, never silently served; verify/repair.
- `POST /api/v1/embeddings/search`: metadata-filtered vector search,
  hits return score + full envelope + citation; reranking reads carried
  metadata (no join-back; test-proven).
- Same envelope on tensors (through slice/int8/low-rank), HDC bindings
  (through cleanup/unbind), hyperedges/entities, export/backup/edge-sync
  byte-for-byte.
- Real embedding adapter (OpenAI-compatible: hosted/Ollama/llama.cpp/
  vLLM; batching, retry, dimension validation, env-only keys) + optional
  sentence-transformers extra; hashing = explicit dev/offline fallback
  surfaced in /ready. Gemma embedding models rejected.
- Production config fail-closed (MCA_X_DEV_MODE replaces the old
  auth-disable flag), structured JSON logging, request size/time limits,
  CORS allowlist, security headers, graceful shutdown, /health vs
  /ready, Prometheus metrics.
- Real ingestion CLI+API: txt/md/html/json/csv (+PDF extra), URLs with
  provenance, chunking+overlap, hash dedup, incremental supersede,
  never auto-VERIFIED.
- SSE streaming inference; Postgres+pgvector backend implemented
  (psycopg extra, migration runner, CI-gated integration tests).
- Docker/compose production profile (app+pgvector+Caddy automatic TLS,
  non-root, healthcheck, limits, log rotation), complete .env.example,
  scripts/deploy.sh one-command, backup/restore both backends, CI
  upgraded (test + docker smoke + postgres jobs; re-paste required).
- Real-data eval harness (BEIR format) + fetch script; measured BEIR
  SciFact full test set (5,183 docs/300 queries): P@5 0.133 vs 0.020
  plain dense, recall 0.612 vs 0.096, tokens 278 vs 1,868, plain dense
  faster. Synthetic benchmarks demoted to mechanism/regression, labelled.
- Benchmark v3 (synthetic): metadata vectors vs plain dense — metadata
  completeness 1.000 vs 0.000, stale-hit 0.000 vs 0.460.
- Load smoke found+fixed shared-connection thread-safety bug; 16-client
  smoke: 400 requests, 0 errors, p95 319 ms. 127 tests (3 CI-gated).
- docs/DEPLOYMENT.md runbook.

## 0.2.0 — Demonstrated retrieval advantage (2026-12-25)
- Structured reranking: domain-confidence weight, entity-match boost,
  epistemic weights (VERIFIED/OBSERVED up, HYPOTHETICAL strongly demoted,
  CONTRADICTED excluded unless explicitly requested), temporal-validity
  exclusion for present-tense queries (historical intent keeps expired
  records), provenance-completeness boost, MMR near-duplicate suppression
  (containment similarity so verbose copies cannot crowd distinct evidence).
- Hypergraph expansion into the ranking: records linked via traversed
  entities enter results with a graph-proximity score + explanation;
  graph admission bypasses domain gating but never epistemic/temporal
  exclusion.
- Compact cited evidence context: one structured line per evidence record
  (claim sentence, epistemic status, source, validity) with dedup and
  adaptive assertable-evidence selection, replacing full chunks.
- Unsupported-conclusion guard: asserted claims cite record + source;
  hypothetical/contradicted/expired/unsourced evidence flagged, never
  asserted; abstention when nothing is assertable.
- Benchmark v2: deterministic 280-record / 40-query corpus with realistic
  distractors (wrong-domain, expired, hypothetical, contradicted, verbose
  duplicate, multi-hop, cross-domain) vs conventional flattened-chunk RAG
  on identical corpus/queries/top-k/context cap. Measured: P@5 0.400 vs
  0.200, recall 1.000 vs 0.500, multi-hop 1.000 vs 0.000, citation
  coverage 1.000 vs 0.000, unsupported 0.000 vs 0.667, mean context
  tokens 165 vs 217; per-mechanism ablations in docs/BENCHMARKS.md.
  Synthetic-corpus caveat applies; v1 seeded smoke kept as regression.
- Model-independence test: identical evidence bundle/context through
  extractive and stub OpenAI-compatible adapters, memory unchanged.
- Store read caches (records/embeddings/contradictions, invalidated on
  write). 90 tests.

## 0.1.0 — Founding release (2026-12-25)
- Domain registry: 14 seeded versioned domains with per-domain validators
  (math, software, physics, legal, causal, cybersecurity, chemistry,
  temporal, spatial, generic); invalid states rejected pre-commit.
- Multidimensional memory: typed records, six independent dimensions,
  epistemic statuses, null-until-calibrated confidence, provenance,
  version history, layers 0–5, decay/consolidation, contradiction
  detection, archival, export, deletion (SQLite authoritative).
- Hypergraph: n-ary hyperedges with roles, directed/causal, temporal
  validity, budgeted BFS traversal, causal path discovery.
- Geometric embeddings: Euclidean hashing + Poincaré-ball hyperbolic,
  versioned spaces, incompatibility refusal, embedding router.
- Experimental tensor memory (dense/sparse/slicing/int8/low-rank with
  measured reconstruction error), HDC/VSA, learned routing (off default).
- Domain-gated hybrid retrieval with plans, budgets, traces; domain
  intersection engine with explicit adapters.
- Neuro-symbolic constraint engine: JSON-Schema subset, safe math,
  FSM, logical rules, tool authorization, validity levels.
- Inference gateway: OpenAI-compatible adapters, env-only keys, fallback,
  no-Gemma policy, Nemotron 3.5 Lightning default / MiniMax M3.1 Flash
  fallback, labelled extractive fallback.
- Reasoning orchestrator with prompt-injection fencing and INFERRED-only
  memory updates.
- API gateway: all versioned REST endpoints, OpenAPI, hashed-key auth,
  RBAC, tenant isolation, rate limiting, tracing, audit, metrics.
- CLI, seed dataset, hardware detection, Android-edge client.
- Benchmark suite vs naive-RAG baseline with measured results
  (docs/BENCHMARKS.md); 79 tests.
- Deployment: Dockerfile, compose CPU/Postgres/GPU-stub profiles,
  Postgres+pgvector migration, backup/restore scripts, optional k8s,
  CI workflow file (copy to .github/workflows/).
