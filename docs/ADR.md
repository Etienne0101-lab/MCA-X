# Architecture Decision Records

## ADR-001: Zero-dependency stdlib + SQLite core
Context: every subsystem must actually run/test anywhere (CPU-only,
air-gapped, Android-edge) with no install step. Decision: Python 3.11+
stdlib + SQLite authoritative core; FastAPI/Postgres/pgvector/TileDB/
Qdrant/llama.cpp/Mamba/Outlines as optional profiles/adapters.
Consequences: maximal portability and reproducibility; single-writer
limits and lexical embeddings are the accepted founding trade-offs, with
documented upgrade paths behind stable APIs.

## ADR-002: Relational hyperedge tables as authoritative hypergraph
Decision: entities/hyperedges/members tables; BFS traversal with budgets.
A dedicated graph engine (Kuzu etc.) only when benchmarks justify it.

## ADR-003: Six typed dimensions, never one vector
Semantic/temporal/relational/causal/epistemic/abstraction are typed
fields, indexes, graph structures and separate embedding spaces.
Confidence is null until calibrated; epistemic status is explicit;
generated statements are never auto-VERIFIED.

## ADR-004: Deterministic routing first; learned routing gated (v0.5.0)
Keyword/intent classification with confidence is transparent and testable.
Centroid learned router ships behind an evaluation gate: it routes only
after beating the deterministic baseline by a configured margin on a
held-out split of consented examples, and auto-disables on regression.
Gumbel-Softmax/STE/GRPO are documented research directions, not code.

## ADR-005: Model policy at the router
No Gemma anywhere (hard exclusion, tested). Default NVIDIA Nemotron 3.5
Lightning where an NVIDIA key exists; MiniMax M3.1 Flash fallback; local
extractive fallback honestly labelled, never presented as an LLM.

## ADR-006: Measured approximation, supported flags (v0.5.0)
Tensor memory and HDC/VSA are supported with config flags
(MCA_X_TENSORS / MCA_X_HDC, default on); learned routing is gate-isolated
(ADR-004); neural arithmetic coding is experimental-archival and
explicit-only. Every compression/approximation reports measured error
against an uncompressed/authoritative baseline; canonicals are never
overwritten by derivatives.
