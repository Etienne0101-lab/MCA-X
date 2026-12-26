# MCA-X — Multidimensional Cognitive Architecture

Autonomous LLM memory, domain intelligence, neuro-symbolic reasoning and
tensor-structured inference infrastructure. MCA-X is an external,
model-independent cognitive substrate: the LLM does generative language
reasoning; MCA-X supplies persistent, typed, structured, evidence-aware,
cross-domain memory and reasoning orchestration.

**Release v0.12.0 — deployment preparation: ranked profile
defaults, screening defect fix, Stephen runbook.** BALANCED/
DENSITY bytes default to unified v9 neural-arith + immune
dictionary (highest-ranking measured architecture vs lzma6
basement / bz2-9 / zstd19 / lzma9e ceiling; ARCHIVAL stays lzma
per superiority gate), repetitive-input unified encode collapse
fixed (0.81 -> 4.82 MB/s), deploy --dry-run preflight, exact
STEPHEN-ONLY runbook in docs/DEPLOYMENT.md. Next codec round
continues later; deployment needs only CI paste + host/domain/keys.

**Release v0.16.0 — MCA-X x PAW integration + cognitive A/B
benchmark.** PawAdapter + REST clients attach MCA-X to PAW
(Pocket AI Workstation) training/generation: epistemic-gated
curriculum corpus for TrainLab, evidence-grounded generation,
vanilla-vs-MCA-X benchmark harness (training/performance/
generation, paired CIs). Docs: docs/PAW_INTEGRATION.md.

**Release v0.15.0 — neural-arith v11: fused-ctx BWT decode
lever + peak preservation.** Fused (zero-run, literal) tokens
with finer classes (run exact <=15, literal exact <=31),
factorized clustered CDF tables in the v10 entropy-coded
header, 14-bit rANS precision (freq-floor waste 20% -> 5%);
fused window decode+expansion, two-level alias, 32-byte SIMD
MTF head. Native ctx decoder sped up in place (legacy v10
streams decode faster, bytes unchanged); ctx path preserved
as explicit `ctx` mode + actual-size candidate below 64 KB.
Docs ratio vs lzma6 +2.37% at 256 KB (peak maintained),
SciFact +5.95/+8.79% at 256 KB/1 MB, encode 2.4-3.4x, decode
medians around the 1.25x mark at 256 KB on the shared-CPU VM
(run variance documented). Superiority gate still not passed
broadly cold — ARCHIVAL stays lzma, version honesty 0.15.0
not 1.0.0. Peak-vs-current table: docs/BENCHMARKS.md v0.15.0.
v1-v10 streams decodable.

**Release v0.14.0 — neural-arith v10: entropy-minimized
ctx-BWT + cyclic logic.** Entropy-coded header (the raw header
was the redundancy), tuned cluster schedule, screened
LZP/LZ/dictionary paths. Docs ratio vs lzma6 basement:
+1.59% (64 KB) / +2.35% (256 KB), was ~-0.1%; SciFact
+3.66/+6.03/+8.67%; encode 2.0-2.8x. Cyclic dictionary priming
converges ~-9% cumulative stored bytes. Superiority gate
(ratio +3%, encode 1.5x, decode 1.25x) still not passed broadly
cold — ARCHIVAL stays lzma, version honesty 0.14.0 not 1.0.0.
Entropy/redundancy + cyclic tables: docs/BENCHMARKS.md v0.14.0.
v1-v9 streams decodable.

**Release v0.11.0 — neural-arith v9: inheritance integration,
fused-token decode symbolization, immune-memory dictionary.**
Cluster-prototype genes inherited across segments (mutation +
selection by measured bits), fused run/literal tokens
(~0.39/byte vs ~0.60 symbols/byte), persistent tenant-isolated
fabric dictionary priming compression of related objects
(held-out -15.7% stored bytes). Measured vs lzma6 basement:
SciFact ratio +2.5/+4.6/+7.2%, encode 1.9-3.3x, decode
0.94-1.09x; docs ratio ~0%. Superiority gate (ratio +3%,
encode 1.5x, decode 1.25x) NOT passed broadly — ARCHIVAL stays
lzma, version honesty 0.11.0 not 1.0.0. Tables:
docs/BENCHMARKS.md v0.11.0. v1-v9 streams decodable,
bit-exact Python reference.

**Release v0.10.0 — neural-arith v8: clustered-CDF BWT + LZP
prefilter + cheaper decode; autopoietic viability analysis.**
Two-pass clustered CDF tables (segment produces its own model
boundary: K=1/4/8 stored prototypes, 128-symbol windows, 3-bit
selectors, decoder zero counting/rebuilding), screened
LZP+BWT path (ratio-neutral on text by ablation, wins on
strongly repetitive data), SA-candidate LZ path, actual-size
path choice. Measured vs lzma6 basement (median-5,
exact-verified): encode 2.3-3.3x; SciFact ratio +2.8/+5.0/
+7.8% (64 KB/256 KB/1 MB, beats bz2-9 at 1 MB); docs ratio
+0.3/+0.4%; decode 1.4-2.0x at 64 KB, 1.0-1.3x larger.
Parity gate passes >=64 KB both corpora; superiority gate
(ratio +3%, encode 1.5x, decode 1.25x) NOT passed broadly
(docs ratio + large-size decode) — ARCHIVAL stays lzma,
version honesty 0.10.0 not 1.0.0. Biomimetic autopoiesis
viability, inheritance prototype, and honest 3x bounds
(3x ratio impossible at segment scale, proven by measured
entropy): docs/AUTOPOIETIC_CODEC.md. Tables:
docs/BENCHMARKS.md v0.10.0. v1-v8 streams decodable,
bit-exact Python reference.

**Release v0.5.0 — build-out: every unfinished component finished.**
Neural arithmetic coding implemented (experimental-archival, exact,
ratio 2.072 vs lzma 2.028 on an 8 KB real-doc sample at ~700× encode
cost); KVTC algorithm components implemented with measured
attention-output error; MXMF fabric parity on Postgres; real GPU
Compose profile (Ollama + NVIDIA reservation); real Android edge app
source (Kotlin, framework-only, APK built in CI); learned-routing
evaluation gate (auto-enable on held-out margin, auto-disable on
regression, consent-gated collection); tensor/HDC promoted with HDC
persistence on both backends; production image ships
OpenZL/zstd/encryption extras; scale paths indexed with exactness
measured at 3,000 records. Remaining exceptions are account/host only:
hosting/domain/TLS, provider keys, CI workflow paste, GPU host,
on-device APK proof. See docs/VERIFICATION.md.

**v0.4.0 — MCA-X Memory Fabric (MXMF).** Adaptive tiered
compression/storage/retrieval beneath MCA-X memory: codec registry +
policy engine (exact fidelity can never go lossy), ACMM tier placement
T0–T4, selective segment retrieval, consolidation, vector/KV/model-
artifact derivatives with quality gates — canonical originals never
replaced, envelope carried end-to-end. See [docs/MXMF.md](docs/MXMF.md)
and the source-verified [audit](docs/MXMF_AUDIT.md). Measured on the
real repo docs corpus: lzma ratio 2.96, structured-json 2.69, vector
derivatives recall@10 0.997 @4x (high) / 0.915 @8x (balanced).

**v0.3.0 — metadata-carrying vectors + real-world deployable.**
Every vector/representation now carries its full epistemic, temporal and
provenance metadata envelope end-to-end (dedicated vector store,
lifecycle-synced, integrity-hashed, metadata-filtered search — no
join-back), and the system ships as a deployable service: fail-closed
auth, real ingestion (files/directories/URLs), real embedding + LLM
provider adapters, streaming, Postgres+pgvector backend, one-command
Docker deployment with automatic TLS ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).

Measured on a **real corpus** (BEIR SciFact, 5,183 documents, 300 test
queries, identical corpus/queries/top-k/context cap, hashing embeddings
for both systems): MCA-X precision@5 **0.133 vs 0.020** plain dense-vector
RAG, recall **0.612 vs 0.096**, MRR **0.526 vs 0.073**, citation coverage
**1.000 vs 0.000**, metadata completeness **1.000 vs 0.000**, mean context
tokens **278 vs 1,868**; plain dense is faster per query (p50 ~85 ms vs
~105 ms). Synthetic benchmarks (v2/v3) are mechanism/regression tests,
labelled as such — see [docs/BENCHMARKS.md, docs/NEURAL_CODEC_RESEARCH.md](docs/BENCHMARKS.md). Zero-dependency Python 3.11+ (stdlib + SQLite)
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
python3 -m unittest discover -s tests        # 155 tests (3 Postgres, CI-gated), no install needed
python3 -m mca_x.benchmark                   # baseline vs MCA-X, measured
python3 -m mca_x.mxmf.benchmark              # MXMF codecs/tiers/CMD, real corpus
python3 -m mca_x mxmf codecs                 # codec registry + availability
python3 -m mca_x seed                        # seed demo dataset -> mca_x.db
MCA_X_DEV_MODE=1 python3 -m mca_x serve --seed   # local dev only: auth disabled, loudly logged
curl -s localhost:8765/api/v1/health
curl -s -X POST localhost:8765/api/v1/reasoning/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Which dependency vulnerability affects Application A, and what version fixes it?"}'
python3 -m mca_x query "Why does sunlight increase photosynthesis rate?"
```

Production auth is **fail-closed**: set
`MCA_X_API_KEYS="key:role:tenant,..."` (roles `reader|writer|admin`,
generate with `python3 -m mca_x create-key`) or the server refuses to
start; `MCA_X_DEV_MODE=1` is the explicit local-dev override. Inference keys are
env-only: `NVIDIA_API_KEY` (default model NVIDIA Nemotron 3.5 Lightning),
`MINIMAX_API_KEY` (MiniMax M3.1 Flash fallback), `LLAMACPP_BASE_URL`, or any
OpenAI-compatible `MCA_X_LLM_BASE_URL`. **No Gemma models anywhere** —
hard-excluded at the inference router (tested). With no provider configured,
answers come from an honestly labelled local extractive fallback, never
presented as an LLM.

Deploy (app + PostgreSQL/pgvector + Caddy automatic TLS):
`cp .env.example .env` → fill in → `./scripts/deploy.sh`.
Single-node SQLite profile and full runbook: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
Ingest real data: `python3 -m mca_x ingest ./docs` or a URL.
Evaluate on a real corpus: `python3 -m mca_x evaluate --corpus … --queries … --qrels …`.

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
| `POST /api/v1/embeddings/generate` · `/embeddings/search` | embeddings; metadata-filtered vector search (score + envelope + citation) |
| `POST /api/v1/ingest` | ingest text/URL (path: admin) with provenance |
| `POST /api/v1/memory/records/{id}/archive` · `/epistemic` | lifecycle transitions, envelope-synced |
| `POST /api/v1/tensors/store` · `/tensors/query` | experimental tensor memory |
| `POST /api/v1/inference/generate` · `GET /api/v1/models` | inference gateway |
| `POST /api/v1/intersection` | cross-domain intersection schema |
| `GET /api/v1/health` · `/ready` · `/metrics` · `/metrics/prometheus` · `/traces/{id}` · `/audit` | observability |

CLI: `python3 -m mca_x {init,seed,serve,query,ingest,benchmark,evaluate,migrate,create-key,backup,restore,export,hardware}`

## Docs

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) ·
[Verification & honest limits](docs/VERIFICATION.md) ·
[Security](docs/SECURITY.md) · [Operations](docs/OPERATIONS.md) ·
[Deployment runbook](docs/DEPLOYMENT.md) ·
[Milestones M0–M12](docs/MILESTONES.md) ·
[Dependency audit](docs/DEPENDENCY_AUDIT.md) ·
[Android edge](docs/ANDROID_EDGE.md) · [ADRs](docs/ADR.md) ·
[Changelog](CHANGELOG.md)

CI: copy `ci/mca-x-ci.yml` to `.github/workflows/mca-x-ci.yml` in the repo
(test + Docker smoke + Postgres/pgvector integration jobs).

MIT license. Legal-domain records are information with provenance, not
legal advice.
