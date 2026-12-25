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
router and remain research-only.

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
- `tensors.py` — EXPERIMENTAL, flag-isolated: dense/sparse ND arrays,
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
  as separate experimental providers behind the same interface.
- `orchestrator.py` — query → plan/decompose → domain select → retrieval →
  evidence assembly → inference → output validation → memory update
  (INFERRED only, never auto-VERIFIED). Retrieved content is fenced as
  untrusted data; prompt injection from memory cannot become a tool call.
- `hdc.py` — EXPERIMENTAL hyperdimensional computing: bipolar hypervectors,
  bind/bundle/role-filler, associative cleanup, measured collision/
  capacity/noise metrics. Approximate by construction; the authoritative
  symbolic store remains SQLite.
- `routing.py` — EXPERIMENTAL learned routing, off by default
  (`MCA_X_LEARNED_ROUTING=1`): validated-example collection, centroid
  classifier, evaluation vs deterministic baseline. Gumbel-Softmax/STE/
  GRPO/bi-level optimization are research-only until they beat the
  baseline on held-out data.
- `server.py` — API gateway on stdlib `http.server`: all versioned REST
  endpoints, OpenAPI document, hashed API-key auth, RBAC
  (reader/writer/admin), tenant isolation, rate limiting, request tracing
  IDs, audit log, metrics. Auth disabled only via explicit
  `MCA_X_AUTH_DISABLED=1` dev flag, reported by `/health`.
- `edge.py` / `hardware.py` — Android-edge client (local SQLite memory,
  offline retrieval/validation, backend sync, graceful degradation) and
  hardware capability detection with CPU fallback. No custom GPU kernels:
  profile first, optimize measured bottlenecks (PyTorch/Triton/CUDA/Vulkan
  evaluated in the dependency audit).

## Data flow for a reasoning query
1. AuthN/Z, rate limit, trace ID. 2. Intent + domain classification,
activation, plan + budgets. 3. Filtered hybrid retrieval inside activated
domains; hypergraph expansion from top-hit entities. 4. Evidence
reconciliation (contradictions, epistemic status, provenance). 5. Optional
intersection schema when ≥2 domains activate. 6. Context assembled under
token budget, fenced as untrusted. 7. Inference via gateway with fallback.
8. Optional structured-output validation. 9. Optional memory update as
INFERRED with model provenance. 10. Trace persisted for audit.
