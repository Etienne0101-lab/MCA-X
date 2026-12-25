# Verification & Honest Limits

## What is proven (155 automated tests; 152 run locally, 3 Postgres CI-gated)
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

Real-corpus evaluation (BEIR SciFact, 5,183 docs / 300 test queries,
identical conditions, hashing embeddings both systems): MCA-X P@5 0.133
vs 0.020 plain dense-vector RAG, recall 0.612 vs 0.096, MRR 0.526 vs
0.073, citation/metadata completeness 1.000 vs 0.000, mean context
tokens 278 vs 1,868; plain dense faster (p50 ~85 vs ~105 ms).
Synthetic mechanism suites: v3 metadata vectors vs plain dense (P@5
0.400 vs 0.065, stale-hit 0.000 vs 0.460, metadata completeness 1.000 vs
0.000) and v2 vs flattened-chunk RAG (P@5 0.400 vs 0.200, multi-hop
1.000 vs 0.000, unsupported 0.000 vs 0.667) with ablations; v1 smoke
ties and is regression only. See docs/BENCHMARKS.md.
MXMF (v0.4.0, 28 tests): lossless codec round-trips byte-exact,
exact-fidelity lossy refusal, structured-json columnar exactness, fuzz
corruption, property-style random objects, ACMM important-old-stays-hot,
selective retrieval segment-read counters, tenant-isolated dedup,
archive-record into cited context, consolidation reversibility,
corrupted-segment detection, interrupted-migration safety, rollback
with records intact, encryption fail-closed, predictive budget +
auto-disable, vector quality gates, KV cache exact/compressed/eviction,
model-artifact dedup/delta/rollback byte-exact, MXMF API + Prometheus.
Model independence is test-proven: identical evidence bundle/context
through extractive and stub OpenAI-compatible adapters, memory
unchanged.

## Honest limits
- **Deployable, not production-certified.** v0.3.0 ships fail-closed
  auth, hardening, ingestion, provider adapters, streaming, a
  Postgres+pgvector backend and a one-command Docker+Caddy deployment.
  Proven locally: everything except the Docker image build/run and the
  Postgres backend, which are proven in CI (this dev VM has no
  docker/psql) once the updated `ci/mca-x-ci.yml` is pasted into
  `.github/workflows/`. Hosting, domain/TLS and provider keys are the
  operator's. Still true:
  backup/restore drills, load testing, and security review. Do not claim
  production readiness beyond what tests prove.
- Synthetic benchmarks (v1/v2/v3) demonstrate mechanism effects, not
  real-world effect sizes. The real-corpus SciFact run is the headline;
  it uses hashing (lexical) embeddings for both systems — trained
  embeddings would raise both, and MCA-X's metadata advantages are
  embedding-model-independent. SciFact has no expired/contradicted
  records, so stale-hit/unsupported mechanisms are only exercised
  synthetically.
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
  llama.cpp server. SSE streaming is implemented (fallback + provider
  delta events); live provider calls remain unverified without keys.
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

- Load smoke (local, SQLite, 41 ingested doc chunks): 16 parallel
  clients × 25 reasoning queries = 400 requests, 0 errors, p50 186 ms,
  p95 319 ms, ~70 req/s (rate limit raised for the measurement; default
  240/min/IP returns 429 beyond it, by design). This found and fixed a
  real thread-safety bug (shared SQLite connection). It is a smoke test,
  not a capacity benchmark; >~100k records/tenant is unbenchmarked.
- Candidate prefilter: above 300 filtered records, full rerank applies
  to the top 300 by preliminary keyword+semantic score (graph expansion
  still scans all). Documented behaviour, measured on SciFact.
