# Verification & Honest Limits

## What is proven (90 automated tests, all passing)
`python3 -m unittest discover -s tests` — domains/validators (math,
software, physics units, legal, causal, verified-requires-provenance),
memory (six dimensions, pre-commit rejection, versioning, tenant
isolation, deletion/export, contradiction, consolidation preserving
provenance, temporal validity), hypergraph (multi-hop, depth/budget
limits, cycle safety, causal paths, temporal queries, member validation),
embeddings (determinism, cosine, Poincaré distance symmetry/identity,
ball projection, incompatible-space refusal, router, hierarchy depth),
tensors (slicing, sparse roundtrip, int8 error bounds, low-rank exactness
on rank-1 and measured error otherwise, store/query, rectangularity),
constraints (JSON Schema, math AST whitelist rejecting code execution,
FSM, logical rules, tool authorization, validity levels), retrieval
(classification, trace/provenance, temporal filter, context budget),
intersection (shared entities, source preservation), inference (Gemma
exclusion, default model order, labelled extractive fallback),
orchestrator (evidence, INFERRED-only memory update, injection fencing),
HDC (bind self-inverse, role-filler retrieval, capacity/noise report),
learned routing (vs baseline, off by default), benchmark smoke, edge
offline recall/sync degradation, hardware detection, full API end-to-end
on an ephemeral port (all endpoint groups, 422 on invalid records), and
auth (key required, RBAC, tenant scoping).

Benchmark v2 (280 records / 40 queries, identical corpus, queries,
top-k and context cap): MCA-X beats conventional flattened-chunk RAG on
precision@5 (0.400 vs 0.200), recall (1.000 vs 0.500), multi-hop
accuracy (1.000 vs 0.000), citation coverage (1.000 vs 0.000),
unsupported-conclusion rate (0.000 vs 0.667) and mean context tokens
(165 vs 217), with per-mechanism ablations. The v1 seeded smoke still
ties (too small to discriminate) and is kept as regression only.
Model independence is test-proven: identical evidence bundle/context
through extractive and stub OpenAI-compatible adapters, memory
unchanged.

## Honest limits
- **Not production-certified.** This is a founding release: single-process
  stdlib HTTP server, SQLite single-writer. Production needs a TLS reverse
  proxy, the Postgres profile (or equivalent) for multi-writer scale,
  backup/restore drills, load testing, and security review. Do not claim
  production readiness beyond what tests prove.
- Benchmark v2 is a deterministic synthetic corpus with controlled
  distractors: it demonstrates mechanism effects, not real-world
  retrieval quality. The comparator is BM25 keyword RAG; a dense-vector
  RAG baseline would score higher on lexical-overlap queries. Natural
  corpus + held-out queries + vector comparator is the next milestone.
- Hashing embeddings are lexical, not trained semantic embeddings; swap in
  a real embedding model behind the same versioned-space metadata.
- Domain classification is deterministic keyword scoring — transparent and
  testable, but brittle outside its vocabulary. Learned routing is
  experimental and off by default.
- Tensor memory, HDC/VSA, and learned routing are experimental and
  flag-isolated; compression/approximation error is measured, never
  assumed away. HDC is not lossless or unlimited-capacity.
- The extractive fallback is not an LLM and says so in every answer.
  Real generation requires a configured provider (env keys) or a local
  llama.cpp server. Streaming generation is not implemented in the stdlib
  server (providers may stream; the gateway currently returns complete
  responses).
- Confidence is null until calibrated; epistemic status is asserted by
  writers/validators, not magically verified. Generated statements are
  never auto-VERIFIED.
- Legal-domain content is information with provenance, not legal advice.
- Android edge is a client module + documented path, not a shipped APK;
  no on-device model is bundled. Full DB/tensor stack stays on the backend.
- GPU profile is a labelled stub (bring your own inference image); no
  custom kernels ship. Profile before optimizing.
- Encryption at rest relies on host/volume encryption; TLS terminates at
  the reverse proxy. API keys are hashed in memory; rotate via env.
