# Changelog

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
