# Changelog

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
