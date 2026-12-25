# MCA-X — Multidimensional Cognitive Architecture

Autonomous LLM memory, domain intelligence, neuro-symbolic reasoning and
tensor-structured inference infrastructure. MCA-X is an external,
model-independent cognitive substrate: the LLM does generative language
reasoning; MCA-X supplies persistent, typed, structured, evidence-aware,
cross-domain memory and reasoning orchestration.

**Release v0.2.0.** Benchmark v2 (280 records, 40 queries, identical
corpus/queries/top-k/context cap vs conventional flattened-chunk RAG):
precision@5 **0.400 vs 0.200**, recall 1.000 vs 0.500, multi-hop
accuracy **1.000 vs 0.000**, citation coverage **1.000 vs 0.000**,
unsupported-conclusion rate **0.000 vs 0.667**, mean context tokens
**165 vs 217** — synthetic controlled-distractor corpus, mechanism
demonstration, not a real-world quality claim; see
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) for methodology, ablations,
and caveats. Zero-dependency Python 3.11+ (stdlib + SQLite)
core — every subsystem runs and is tested anywhere, CPU-only, air-gapped,
or Android-edge-adjacent, with no install step. PostgreSQL/pgvector,
Qdrant, TileDB, llama.cpp, Mamba, Outlines and friends are evaluated in
[docs/DEPENDENCY_AUDIT.md](docs/DEPENDENCY_AUDIT.md) and shipped as optional
compose profiles / SQL migrations / adapter interfaces, not hard
dependencies.

> Honest scope: external memory does **not** eliminate transformer
> attention complexity, and tensor slicing does **not** change the
> complexity of an underlying transformer. Benefits are measured, not
> asserted — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and
> [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Quickstart

```bash
cd mca-x
python3 -m unittest discover -s tests        # 90 tests, no install needed
python3 -m mca_x.benchmark                   # baseline vs MCA-X, measured
python3 -m mca_x seed                        # seed demo dataset -> mca_x.db
MCA_X_AUTH_DISABLED=1 python3 -m mca_x serve --seed   # http://127.0.0.1:8765
curl -s localhost:8765/api/v1/health
curl -s -X POST localhost:8765/api/v1/reasoning/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Which dependency vulnerability affects Application A, and what version fixes it?"}'
python3 -m mca_x query "Why does sunlight increase photosynthesis rate?"
```

Production auth: set `MCA_X_API_KEYS="key:role:tenant,..."` (roles
`reader|writer|admin`) instead of `MCA_X_AUTH_DISABLED`. Inference keys are
env-only: `NVIDIA_API_KEY` (default model NVIDIA Nemotron 3.5 Lightning),
`MINIMAX_API_KEY` (MiniMax M3.1 Flash fallback), `LLAMACPP_BASE_URL`, or any
OpenAI-compatible `MCA_X_LLM_BASE_URL`. **No Gemma models anywhere** —
hard-excluded at the inference router (tested). With no provider configured,
answers come from an honestly labelled local extractive fallback, never
presented as an LLM.

Docker: `docker compose up --build` (CPU profile). Optional:
`docker compose --profile postgres up` (PostgreSQL + pgvector),
`--profile gpu` (inference-server stub — bring your own image).

## Architecture

```
USER / APPLICATION
        |
  API GATEWAY            auth (hashed keys, RBAC, tenants), rate limit, tracing
        |
  REASONING ORCHESTRATOR plan -> domain select -> retrieval -> evidence ->
        |                inference -> output validation -> memory update
  +-----+------+-----------+-------------+
  |            |           |             |
DOMAIN      DOMAIN-     HYPERGRAPH    CONSTRAINT
REGISTRY    GATED       ENGINE        ENGINE
(14 seeded, RETRIEVAL   (n-ary edges, (schema/math/
 versioned, (hybrid     BFS budgets,  FSM/rules/
 validators) BM25+sem)  causal paths) tool auth)
  |            |           |             |
  +-----+------+-----------+-------------+
        |
  MULTIDIMENSIONAL MEMORY (SQLite authoritative)
  6 dimensions: semantic / temporal / relational / causal /
  epistemic / abstraction — typed fields, not one vector
        |
  GEOMETRIC EMBEDDINGS (Euclidean + Poincaré-ball, versioned spaces)
  TENSOR MEMORY (experimental) · HDC/VSA (experimental)
  LEARNED ROUTING (experimental, off by default)
        |
  INFERENCE GATEWAY (OpenAI-compatible: cloud / llama.cpp / local)
```

Every knowledge record carries: UUID, domain, entity references, type,
content, temporal validity, source provenance, epistemic status
(`OBSERVED/INFERRED/HYPOTHETICAL/CONTRADICTED/UNKNOWN/VERIFIED`), optional
calibrated confidence (null until calibrated), relationships, schema
version, ACL/tenant, timestamps, embedding reference, version history.
Invalid structured states are rejected before commit by per-domain
validators (math dimensional/symbolic/proof-state, software syntax/type/
dependency, physics unit/dimensional analysis, legal jurisdiction/
authority/citation/uncertainty, …).

Memory layers 0–5 (KV cache → working → episodic → semantic/relational →
procedural → archive) with importance, temporal decay, consolidation,
contradiction detection, archival, export and user deletion. Provenance is
never discarded. Retrieved content is untrusted data, fenced in prompts,
never a tool instruction.

## API (versioned REST, OpenAPI at `/api/v1/openapi.json`)

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/reasoning/query` · `/reasoning/plan` | orchestrated query / plan |
| `POST,GET /api/v1/domains` · `GET /domains/{id}` · `POST /domains/{id}/validate` | domain registry |
| `POST /api/v1/memory/records` · `GET,DELETE /memory/records/{id}` · `POST /memory/search` | typed memory |
| `POST /api/v1/memory/consolidate` · `GET /memory/export` | retention / export |
| `POST /api/v1/hypergraph/entities` · `/hyperedges` · `/traverse` · `/causal-path` | hypergraph |
| `POST /api/v1/embeddings/generate` | Euclidean / Poincaré embeddings |
| `POST /api/v1/tensors/store` · `/tensors/query` | experimental tensor memory |
| `POST /api/v1/inference/generate` · `GET /api/v1/models` | inference gateway |
| `POST /api/v1/intersection` | cross-domain intersection schema |
| `GET /api/v1/health` · `/metrics` · `/traces/{id}` · `/audit` | observability |

CLI: `python3 -m mca_x {init,seed,serve,query,ingest,benchmark,backup,restore,export,hardware}`

## Docs

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) ·
[Verification & honest limits](docs/VERIFICATION.md) ·
[Security](docs/SECURITY.md) · [Operations](docs/OPERATIONS.md) ·
[Milestones M0–M12](docs/MILESTONES.md) ·
[Dependency audit](docs/DEPENDENCY_AUDIT.md) ·
[Android edge](docs/ANDROID_EDGE.md) · [ADRs](docs/ADR.md) ·
[Changelog](CHANGELOG.md)

CI: copy `ci/mca-x-ci.yml` to `.github/workflows/mca-x-ci.yml` in the repo.

MIT license. Legal-domain records are information with provenance, not
legal advice.
