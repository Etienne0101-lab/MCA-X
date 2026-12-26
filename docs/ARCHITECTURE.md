# MCA-X Architecture

## Principle
Separate neural language generation from persistent knowledge storage,
semantic retrieval, temporal memory, relational/hypergraph memory, causal
reasoning, epistemic tracking, domain constraints, cross-domain inference,
evidence validation, memory consolidation, and reasoning orchestration.
The LLM interprets and generates; MCA-X remembers, structures, retrieves,
reconciles, and validates.

External memory does not eliminate transformer attention complexity.
Tensor slicing does not change the complexity of an underlying transformer.
Constant-time sub-manifold slicing is not guaranteed: index structure, data
distribution, filtering and retrieval depth decide actual cost. Hard
constraints bind typed records, symbolic operations, structured decoding
and tool execution — an external backend cannot prune arbitrary transformer
hidden states. STE/Gumbel-Softmax/GRPO are unnecessary for a deterministic
router and remain documented research directions (no code).

## Consolidation decision (founding release)
Zero-dependency Python 3.11+ stdlib + SQLite core, so every subsystem
actually runs and is tested anywhere (CPU-only, air-gapped, Android-edge).
FastAPI/PostgreSQL/pgvector/TileDB/Qdrant/llama.cpp/Mamba/Outlines are
evaluated (DEPENDENCY_AUDIT.md) and shipped as optional compose profiles,
SQL migrations (`database/postgres/001_init.sql`) and adapter interfaces —
not hard dependencies. Relational hyperedge tables are the authoritative
hypergraph; a dedicated graph engine only if benchmarks justify it.

## Subsystems (package `mca_x/`)
- `domains.py` — 14 seeded versioned domains (formal mathematics, formal
  logic, software engineering, computer science, cybersecurity, physics,
  chemistry, biology, temporal, causal, spatial, legal/regulatory, general
  knowledge, scientific research): ontology, types, valid values, permitted
  operations, required evidence, validation/contradiction rules, temporal
  semantics, cross-domain compatibility, schema version. Per-domain
  validators: math (dimensional consistency via SI exponent vectors,
  symbolic/equation AST checks, proof-state), software (syntax via `ast`,
  dependency/interface contracts), physics (unit/dimensional analysis,
  conservation flags), legal (jurisdiction, temporal applicability,
  authority, citation, explicit uncertainty), causal (mechanism required
  for VERIFIED), cybersecurity (CVE form, affected versions), chemistry
  (atom balance), temporal/spatial checks, plus a generic rule layer.
  Invalid states are rejected pre-commit.
- `store.py` — SQLite authoritative store: domains, typed records with six
  independent dimensions (semantic/temporal/relational/causal/epistemic/
  abstraction — never forced into one vector), version history, entities,
  n-ary hyperedges with member roles (directed/causal, temporal validity,
  evidence/provenance), tensors, audit log, routing examples, retrieval
  traces. Layers 0–5, importance + temporal decay, consolidation
  (archive, never delete, provenance preserved), contradiction detection
  (conflicting subject/predicate values + explicit negation), export,
  user deletion, online backup.
- Hypergraph traversal: BFS with depth limit (≤6), visited-set cycle
  detection, resource budget, temporal `as_of` filtering, causal path
  discovery over cause→effect roles.
- `embeddings.py` — deterministic local hashing embeddings (Euclidean,
  cosine) and Poincaré-ball hyperbolic embeddings (projection/clipping,
  numerically stable distance, hierarchy depth). Versioned spaces;
  incompatible geometry/dim/model/version comparisons are refused without
  an explicit transformation. Embedding router sends hierarchy/taxonomy
  tasks to hyperbolic, the rest to Euclidean. Hashing embeddings are a
  lexical-semantic baseline, not a trained semantic model.
- `tensors.py` — supported tensor memory (`MCA_X_TENSORS=0` disables
  endpoints): dense/sparse ND arrays,
  slicing, int8 quantization, low-rank matrix approximation by deflated
  power-iteration SVD. Reconstruction RMSE + compression ratio measured
  against the uncompressed baseline; integrity hash, domain/coordinate/
  compression metadata, provenance, versioning. Low-rank compression is
  never assumed to preserve reasoning-relevant information.
- `retrieval.py` — domain-gated pipeline: intent classification,
  deterministic domain classification with confidence, multi-domain
  activation (incl. intent-driven causal/temporal activation), retrieval
  plan, metadata/temporal/epistemic filtering, hybrid BM25-ish keyword +
  semantic search, hypergraph expansion, evidence reconciliation
  (contradictions surfaced), context assembly under a token budget, query
  budgets, auditable retrieval traces with explanations/provenance.
- `intersection.py` — cross-domain engine: shared entities/concepts,
  terminology resolution (including deliberately non-equivalent terms),
  canonical entity-ID mapping, task-scoped versioned intersection schema,
  explicit per-domain adapters preserving source invariants, contradiction
  identification, unified context. Source records never overwritten;
  embedding spaces never blindly merged.
- `constraints.py` — neuro-symbolic validation: JSON-Schema subset, type
  validation, safe math expressions (AST whitelist, no arbitrary code
  execution), finite-state machines, logical rules, tool-call
  authorization + schema validation, structured-output validation.
  Explicit levels: syntactic / structural / logical / empirical /
  scientific — passing one never implies the next.
- `inference.py` — model-independent gateway: registry + capability
  metadata, OpenAI-compatible adapters via `urllib` (cloud, llama.cpp
  server, any compatible endpoint; env keys only), timeout/retry/fallback,
  health, approximate token accounting (provider pricing not hardcoded).
  Policy: no Gemma anywhere (hard-excluded, tested); default NVIDIA
  Nemotron 3.5 Lightning, MiniMax M3.1 Flash fallback. No provider →
  honestly labelled local extractive fallback, never presented as an LLM.
  MLA is investigated as a property of compatible model servers, never
  retrofitted into arbitrary pretrained models; Mamba/SSM hybrids plug in
  as separate providers behind the same interface if an operator runs
  one (evaluated in DEPENDENCY_AUDIT.md, not shipped code).
- `orchestrator.py` — query → plan/decompose → domain select → retrieval →
  evidence assembly → inference → output validation → memory update
  (INFERRED only, never auto-VERIFIED). Retrieved content is fenced as
  untrusted data; prompt injection from memory cannot become a tool call.
- `hdc.py` — supported hyperdimensional computing (`MCA_X_HDC=0`
  disables endpoints): bipolar hypervectors, bind/bundle/role-filler,
  associative cleanup, measured collision/capacity/noise metrics,
  envelope-carrying bindings persisted on SQLite and Postgres.
  Approximate by construction; the authoritative symbolic store remains
  the record store.
- `routing.py` — learned routing behind an evaluation gate
  (`MCA_X_LEARNED_ROUTING=auto|off`, default auto): consent-gated
  example collection, centroid classifier, deterministic held-out split;
  the gate enables learned routing only when it beats the deterministic
  baseline by the configured margin and auto-disables on regression.
  Gumbel-Softmax/STE/GRPO/bi-level optimization are documented research
  directions, not components.
- `server.py` — API gateway on stdlib `http.server`: all versioned REST
  endpoints, OpenAPI document, hashed API-key auth, RBAC
  (reader/writer/admin), tenant isolation, rate limiting, request tracing
  IDs, audit log, metrics + Prometheus, `/ready`, security headers,
  CORS allowlist, body-size/time limits, structured JSON logging,
  graceful shutdown, SSE streaming. Fail-closed auth; disabled only via
  explicit `MCA_X_DEV_MODE=1`, reported by `/health` + `/ready`.
- `envelope.py` — MetadataEnvelope (below). `ingest.py` — real
  ingestion. `config.py` — fail-closed settings. `pgstore.py` —
  Postgres+pgvector backend, same store interface. `evaluate.py` —
  real-corpus evaluation harness.
- `edge.py` / `hardware.py` + `android/` — Android edge: Python client
  (local SQLite memory, offline retrieval/validation, backend sync,
  graceful degradation) and a framework-only Kotlin app (local SQLite,
  offline envelope search, Keystore-encrypted API key, sync push/pull,
  hardware detection; debug APK built in CI). No custom GPU kernels:
  the GPU profile serves a local inference runtime (Ollama) — profile
  first, optimize measured bottlenecks.
- `mxmf/` — Memory Fabric: codec registry/policy (incl. neural
  arithmetic coding, experimental-archival), ACMM tiers, SQL-indexed
  manifest search, selective retrieval, consolidation, KVTC algorithm
  components + session KV cache, model-artifact repository; one fabric
  logic over SQLite/filesystem and Postgres/BYTEA. See docs/MXMF.md.

## Data flow for a reasoning query
1. AuthN/Z, rate limit, trace ID. 2. Intent + domain classification,
activation, plan + budgets. 3. Filtered hybrid retrieval inside activated
domains; hypergraph expansion from top-hit entities. 4. Evidence
reconciliation (contradictions, epistemic status, provenance). 5. Optional
intersection schema when ≥2 domains activate. 6. Context assembled under
token budget, fenced as untrusted. 7. Inference via gateway with fallback.
8. Optional structured-output validation. 9. Optional memory update as
INFERRED with model provenance. 10. Trace persisted for audit.


## Metadata-carrying vectors (v0.3.0)

Dense-vector RAG normally carries no epistemic, temporal or provenance
metadata — a bare vector cannot say whether it is contradicted, expired,
or where it came from. In MCA-X **every representation carries the full
envelope**, and search/reranking read metadata from the carried envelope,
not by joining back to the record:

```
record ──write (one transaction)──> embeddings table row
                                    ├─ vector (Euclidean / Poincaré / provider space)
                                    ├─ metadata JSON = MetadataEnvelope
                                    └─ indexed filter columns (domain, epistemic,
                                       valid_from/until, source_id, archived)
```

| Envelope field | Meaning |
|---|---|
| `record_id`, `tenant_id`, `domain_id`, `entity_ids`, `record_type` | identity + scope |
| `epistemic_status`, `confidence` | OBSERVED/INFERRED/HYPOTHETICAL/CONTRADICTED/UNKNOWN/VERIFIED; null until calibrated |
| `temporal{valid_from, valid_until, recorded_at, superseded_by}` | validity window + supersession |
| `provenance{source_id, source_type, source_uri, author, retrieved_at, derivation[]}` | origin + append-only derivation chain (ingest, update, consolidation, compression, backfill…) — never stripped |
| `relationships`, `abstraction_level`, `memory_layer`, `importance`, `acl` | structure + retention + access |
| `schema_version`, `record_version`, `content_hash`, `created_at`, `updated_at`, `archived` | versioning + staleness detection |
| `embedding_space{space_id, geometry, model, version, dim}` | which space the vector lives in |
| `metadata_hash` | SHA-256 over the canonical envelope; tamper-evident |

Lifecycle sync is atomic with record writes (create/update/epistemic
change/contradiction/supersede/archive/delete/consolidation). A vector
whose envelope no longer matches its record (content hash / version /
metadata hash) is **excluded from search and flagged stale**, never
silently served; `verify_embeddings`/`repair_stale_embeddings` audit and
re-embed. `POST /api/v1/embeddings/search` filters on the carried
columns and returns score + full envelope + citation per hit. The same
envelope rides tensor entries (intact through slicing/int8/low-rank),
HDC/VSA bindings (intact through cleanup/unbinding), hyperedge/entity
responses, export/backup/edge-sync (byte-for-byte round-trip), and
provider-embedding vectors — swapping hashing → trained model changes
only the space metadata. Postgres profile: `embeddings` table with
pgvector column + envelope JSONB + HNSW/filter indexes
(`database/postgres/002_metadata_vectors.sql`).

## Backends

One store interface, two backends: SQLite (zero-dependency, single-node,
WAL, thread-safe serialized access) and PostgreSQL+pgvector (production
profile, psycopg optional extra, migration runner). Retrieval,
orchestration and the API are backend-agnostic.
