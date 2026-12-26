# Verification & Honest Limits

## What is proven (206 automated tests; 200 run locally, 6 Postgres-gated)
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
learned routing (evaluation gate enables only on held-out margin,
auto-disables on regression, consent-gated collection), benchmark smoke, edge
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
MXMF (28 tests) + v0.5.0 build-out (24 tests + 3 new Postgres tests): lossless codec round-trips byte-exact,
exact-fidelity lossy refusal, structured-json columnar exactness, fuzz
corruption, property-style random objects, ACMM important-old-stays-hot,
selective retrieval segment-read counters, tenant-isolated dedup,
archive-record into cited context, consolidation reversibility,
corrupted-segment detection, interrupted-migration safety, rollback
with records intact, encryption fail-closed, predictive budget +
auto-disable, vector quality gates, KV cache exact/compressed/eviction,
model-artifact dedup/delta/rollback byte-exact, MXMF API + Prometheus.
v0.5.0: neural arithmetic coding exact round-trips (empty/1-byte/
repetitive/random/real-doc), corruption/truncation/pinned-param refusal,
input cap, never profile-selected; KVTC PCA/bit-allocation invariants,
attention-error ordering by profile, session-cache kvtc + exact
fallback + eviction; routing gate both directions; HDC persistence +
unbind on SQLite and Postgres; tensor supported status; vector-search
top-k identical to brute force with bounded envelope materialization;
manifest SQL filter parity incl. LIKE-escape; Postgres fabric parity
(put/get/tier/search/consolidate/metrics/artifacts/rollback+re-init)
verified locally against real PostgreSQL 16.2 (pgserver) and re-proven
in CI against pgvector/pg16.
v0.6.0-v0.7.0 neural-arith v2/v3/v4/v5: exact round-trips all
modes, Python/native byte identity, v1-v5 legacy decode via
registry, DP optimal <= greedy on crafted input, corruption/
truncation/bad-version/snapshot-desync refusal (SHA-256),
parallel == serial above one block, triple-gate Pareto logic,
CI-safe encode/decode parity margins vs lzma6.
Model independence is test-proven: identical evidence bundle/context
through extractive and stub OpenAI-compatible adapters, memory
unchanged.

## Honest limits
- **Deployable, not production-certified.** Fail-closed auth, hardening,
  ingestion, provider adapters, streaming, Postgres+pgvector backend
  (incl. MXMF fabric), production-extras Docker image and one-command
  Docker+Caddy deployment. Postgres paths are proven locally against
  real PostgreSQL 16.2; Docker image build/run, GPU compose rendering
  and the Android APK compile are proven in CI once the updated
  `ci/mca-x-ci.yml` is pasted into `.github/workflows/` (this dev VM
  has no docker/Android SDK). Hosting, domain/TLS, provider keys and
  GPU hardware are the operator's. Still true: backup/restore drills
  beyond the CI pg_dump check, load testing, and security review. Do
  not claim production readiness beyond what tests prove.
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
  testable, but brittle outside its vocabulary. Learned routing takes
  over only when the gate proves a held-out margin over deterministic
  (default margin 0.05, ≥20 consented examples); it auto-disables on
  regression. With no consented examples, deterministic routing runs.
- Tensor memory and HDC/VSA are supported (config flags MCA_X_TENSORS /
  MCA_X_HDC, default on); compression/approximation error is measured,
  never assumed away. HDC is not lossless or unlimited-capacity.
- Neural arithmetic coding is experimental-archival by design: exact
  and ratio-competitive, ~700× slower than lzma; explicit request only.
- KVTC algorithm components run locally; compressing a live model's
  internal KV requires a local runtime exposing KV state (operator
  hardware). Attention-error numbers are on doc-embedding matrices,
  not a trained model's KV.
- The extractive fallback is not an LLM and says so in every answer.
  Real generation requires a configured provider (env keys) or a local
  llama.cpp server. SSE streaming is implemented (fallback + provider
  delta events); live provider calls remain unverified without keys.
- Confidence is null until calibrated; epistemic status is asserted by
  writers/validators, not magically verified. Generated statements are
  never auto-VERIFIED.
- Legal-domain content is information with provenance, not legal advice.
- Android edge is a real framework-only Kotlin app source (`android/`)
  plus the Python edge client; the debug APK compiles in CI after the
  workflow paste — no on-device proof is claimed until it runs on the
  S24 FE. No on-device model is bundled.
- GPU profile is a real Compose profile (Ollama + NVIDIA reservation +
  healthchecks + app wiring); CI validates rendering. GPU execution
  requires the operator's NVIDIA host + Container Toolkit. No custom
  kernels ship.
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
  still scans all). Measured top-8 overlap vs no-prefilter brute force:
  0.875 on the 3,000-record scale corpus. Vector search itself is exact
  (bounded materialization, brute-force-identical top-k, tested).
- Sweep (v0.5.0): every stub/unavailable/experimental/TODO hit in the
  tree was built out, removed, or reclassified. Remaining legitimate
  labels: optional-extra codecs report unavailable on bare-metal
  (production image installs them; CI asserts), neural-arith
  experimental-archival (by design), GRPO/STE/Gumbel documented
  research directions (no code, none implied), Mamba/SSM + TileDB
  evaluated-and-deferred in DEPENDENCY_AUDIT.md, test transport doubles.

- v0.6.0 neural-arith v2: exact round-trips (empty/1-byte/random/
  docs 8 KB/64 KB), v1 legacy decode via registry, Python/native
  byte-identical streams, corruption/truncation/bad-magic refused,
  parallel == serial output, CI-safe encode parity assertion
  (<=1.5x lzma6 at 64 KB; measured <=1.0x on reference VM).
- v0.7.0 neural-arith v3: exact round-trips both modes
  (empty/1-byte/random/docs 8 KB/64 KB), v1+v2 legacy decode via
  registry, Python/native byte-identical streams both modes
  (also verified at 64 KB docs + SciFact during development),
  DP optimal <= greedy size on crafted input, corruption/
  truncation/bad-magic/bad-mode refused, parallel == serial
  output, joint archival gate logic (ratio-only or speed-only
  pass does not promote), CI-safe fast-encode parity (<=1.5x
  lzma6) + optimal ratio (<=1.02x lzma6 size) assertions.
  Benchmark exactness verified every row both corpora.

- v0.8.0 neural-arith v6 unified: exact round-trips (edge cases
  incl. >64 KiB entropy segments, 200 KB), Python<->native byte
  identity, v1-v5 legacy decode via registry, corruption/
  truncation/bad-magic/bad-version refusal, parallel=serial
  (1.5 MB), unified default + gate assertion, CI-safe parity
  margins; ASAN/UBSAN clean incl. corrupt-stream decode (slot
  guard). Full suite 213 tests (207 pass locally, 6 Postgres
  CI-gated skips).
- v0.9.0 neural-arith v7 unified: exact round-trips all modes
  (edge cases incl. random/all-bytes/docs), Python<->native
  byte identity, v1-v6 legacy decode via registry, corruption/
  truncation/bad-version refusal, parallel=serial (1.5 MB),
  screening/path-choice, gate tiers (parity vs superiority),
  CI-safe encode-superiority floor; ASAN/UBSAN clean incl.
  200-flip corrupt sweep per mode (docs64/SciFact256).

- v0.10.0 neural-arith v8 unified: exact round-trips all modes
  (edge cases incl. random/all-bytes/0xF2 runs/docs), Python
  <->native byte identity (incl. 64 KB + repetitive LZP path),
  v1-v7 legacy decode via registry, corruption/truncation/
  bad-version/selector-region refusal, parallel=serial
  (1.5 MB), screening/path-choice (text ctx-bwt, repetitive
  lzp+ctx-bwt), LZP round-trip/refusal, gate tiers, CI-safe
  encode-superiority + decode-parity floors; ASAN/UBSAN clean
  incl. 200-flip corrupt sweep per mode (docs64/SciFact256/
  repetitive64) + truncations. Full suite 230 tests
  (224 pass locally, 6 Postgres CI-gated skips).

- v0.11.0 neural-arith v9 unified: exact round-trips all modes
  incl. dict (edge cases incl. random/all-bytes/0xF2/docs),
  Python<->native byte identity incl. genes + dictionary,
  inheritance chain + selection, missing/mismatched/version
  dictionary refusal, fabric dictionary tenant isolation /
  apoptosis prune / old-version decode / consolidation train /
  rollback, v1-v8 legacy decode, corruption refusal,
  parallel=serial (inherit=False; parallel is cold per block,
  documented); ASAN/UBSAN clean incl. 200-flip corrupt sweep
  per mode (interpreter-exit leaks only under LSan).
- v0.12.0 deployment prep: ranked profile defaults tested vs
  docs, screening-collapse regression test, deploy --dry-run
  preflight exercised, load smoke 400/0 errors p50 115 ms
  p95 196 ms, backup/restore drill incl. dictionary tables,
  health/ready/metrics/prometheus + graceful shutdown verified
  locally (SQLite); Docker/compose/APK proofs in CI after
  Stephen pastes final workflow (no Docker in dev VM).
- v0.14.0 neural-arith v10: exact round-trips all modes incl.
  full-alphabet, native/reference byte identity, legacy v9 via
  codec registry, corruption refusal, dictionary priming +
  missing/mismatched refusal, cyclic convergence, gate v10
  rows (tests/test_neural_arith_v10.py, 9 tests).

- v0.15.0 neural-arith v11: exact round-trips all modes
  (unified/bwt/lzp-bwt/lz/ctx/dict) incl. full-alphabet ctx
  fallback, native bit-exact with Python reference, legacy
  v10 stream decode via registry, corruption refused (native
  + reference), dictionary priming/refusal, parallel=serial
  multi-block, unified small-input actual-size selection.
  Load smoke re-measured: 16 clients x 25 = 400 reasoning
  queries, 0 errors, p50 123 ms, p95 248 ms, 97.6 req/s
  (peak ~105 req/s p50 115 ms; shared-CPU variance). Import
  startup 0.19 s, RSS 22 MB.
