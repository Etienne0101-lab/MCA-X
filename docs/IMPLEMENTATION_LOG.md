# MXMF Implementation Log

Consolidated phases (Stephen's ultra-efficient consolidation directive):

| Phase | Milestones | Delivered |
|---|---|---|
| A | MXMF-0 audit, 1 object model, 2 codec registry (+3 OpenZL adapter) | docs/MXMF_AUDIT.md; mca_x/mxmf/objects.py, codecs.py (registry, CCO policy, 10 codecs) |
| B | MXMF-4 ACMM, 5 selective retrieval, 8 dedup, 11 consolidation | acmm.py, fabric.py (tiers T0–T4, segments, MMI manifest, MCE, encryption, tenant isolation, API+CLI) |
| C | MXMF-6 vector quant, 7 KV cache, 9 model artifacts, 10 neural archival | specialized.py with honest labels + quality gates |
| D | MXMF-12 predictive, 13 hardening/benchmarks/ops | predictive prefetch, hardware detection, profiles, benchmark.py, Prometheus metrics, tests, docs, CI |

## Files added/modified (v0.4.0)
- Added: mca_x/mxmf/{__init__,codecs,objects,acmm,fabric,specialized,
  benchmark}.py, tests/test_mxmf.py (28 tests), docs/MXMF.md,
  docs/MXMF_AUDIT.md, docs/IMPLEMENTATION_LOG.md,
  database/postgres/003_mxmf.sql.
- Modified (additive): mca_x/server.py (mxmf routes + metrics),
  mca_x/cli.py (mxmf subcommands), pyproject.toml (0.4.0, extras
  zstd/openzl/encryption), mca_x/__init__.py (0.4.0), ci/mca-x-ci.yml
  (mxmf benchmark smoke + openzl extra install), .env.example,
  README/CHANGELOG/docs updates.
- No existing API, schema, or record format changed. Migrations are
  additive mxmf_* tables with tested rollback.

## Dependencies
Core remains zero-dependency. Optional extras only: zstandard,
openzl+numpy, cryptography. OpenZL 0.3.0 wheel verified in a venv
(structured JSON round-trip exact, ratio 2.44 on BENCHMARKS.md);
absent in base env → capability-detected fallback.

## Test results
155 tests total: 152 pass locally, 3 Postgres CI-gated (127 pre-existing
all still pass + 28 new MXMF). MXMF benchmark on real repo docs corpus
(12 docs, 63,483 bytes): see docs/BENCHMARKS.md.

## Known defects / limits
- Postgres MXMF backend not yet implemented (DDL shipped; endpoints
  error clearly on pg profile rather than simulating).
- structured-json columnar ratio ≈ zlib on content-dominated payloads
  (measured; wins only where key/enum repetition dominates).
- zstd via system binary is slower than the python module (subprocess).
- Vector quantization is TurboQuant-style, not official TurboQuant;
  archival profile recall@10 0.58 on hashing embeddings — quality gate
  exists precisely to disable such profiles for production use.
- KV cache is local boundary infrastructure, not KVTC.
- Neural archival unavailable (experimental interface only).
- >~100k objects/tenant unbenchmarked; manifest search scans metadata.

## Next actions
1. Stephen re-pastes ci/mca-x-ci.yml once (docker + postgres + mxmf
   jobs), then provides host/account info for deployment.
2. Postgres MXMF backend behind the same fabric interface.
3. Trained-embedding vector-profile re-benchmark once provider keys exist.
4. OpenZL trained profiles on representative record collections.

## v0.5.0 build-out (2026-12-25)

Stephen's correction applied: "build out" (not vote out) neural
arithmetic coding and every other unfinished component before pushing,
except components needing his account/host details.

| Component | Built out | Proof |
|---|---|---|
| Neural arithmetic coding | `mca_x/mxmf/neural_arith.py`: neural context-mixing MLP + exact range coder, pinned params, cap/chunking, corruption detection; registry experimental-archival | exact round-trip tests; ratio 2.072 vs lzma 2.028/zstd 1.948 (8 KB sample), ~700× encode cost |
| KVTC | `mca_x/mxmf/kvtc.py`: PCA calibration, bit allocation, quantization, entropy coding, attention error; SessionKVCache mode="kvtc" + exact fallback | 256-token balanced ratio 2.626, attn relFrob 0.054, cosine 0.9986 |
| Postgres MXMF | dialect-adapter fabric parity, BYTEA segments, migrations 003+004, rollback+re-init | integration tests vs real PostgreSQL 16.2 locally; pgvector/pg16 in CI |
| GPU profile | `docker-compose.gpu.yml`: pinned Ollama, NVIDIA reservation, init pull, healthchecks, app wiring | CI `docker compose config` rendering; execution = host exception |
| Android edge | `android/` framework-only Kotlin app: SQLite, offline envelope search, Keystore API key, sync, hardware detection | CI android-build debug APK (after workflow paste); no on-device claim yet |
| Learned routing | RoutingGate held-out margin auto-enable/auto-disable, consent collection, API + plan labelling | gate tests both directions |
| Tensor/HDC | supported status, config flags, HDC persistence both backends + endpoints, benchmark rows | tests + measured rows |
| Production extras | image installs `production` extras by default | CI docker assertion (OpenZL/zstd/Fernet) |
| Scale | SQL-indexed manifest, exact bounded-materialization vector search, candidate_limit param | 3,000-record benchmark; brute-force-identical top-k test; prefilter overlap 0.875 measured |

Also fixed en route (found by running the pg suite locally): fresh
installs no longer require pgcrypto; `record_versions.record_id` is
TEXT (migration 004 repairs existing DBs); counter-upsert ambiguity and
predictive GROUP BY on Postgres; boolean/JSONB dialect handling.

Files added: mca_x/mxmf/neural_arith.py, mca_x/mxmf/kvtc.py,
database/postgres/004_v050_buildout.sql, docker-compose.gpu.yml,
android/ (Gradle + Kotlin app), tests/test_v050_buildout.py (24 tests).
Modified additively; no existing API/record format broken (tensor
`experimental` key kept, now False with `status: supported`;
`GET /api/v1/memory/records`, routing and HDC endpoints are additive).

Test results: 182 total — 176 pass locally, 6 Postgres-gated (also run
locally against real PG 16.2: 6/6 pass).

Remaining exceptions (account/host only): hosting/domain/DNS/TLS;
LLM + embedding provider keys; Stephen's single CI re-paste (then
Docker/APK/GPU-render proofs land); live model-internal KV on a local
runtime; GPU execution on an NVIDIA host; on-device APK proof on the
S24 FE. Sweep classification: docs/VERIFICATION.md.

## v0.6.0 — neural-arith v2 LZMA encode-time parity (2026-12-25)
Research doc `docs/NEURAL_CODEC_RESEARCH.md`; integer context-mixing
+ LZ/repeat-offset hybrid, native C99 accelerator with bit-exact
Python reference, parallel 1 MiB blocks, v1 legacy decode, gated
ARCHIVAL candidate. Encode beats lzma6 at 64 KB+ (SciFact), ratio
trails 3-9% — gate not passed, ARCHIVAL stays lzma. 190 tests.

## v0.7.0 — neural-arith v3 optimal parser (2026-12-25)
Price-based DP optimal parser (segment-frozen price snapshot,
EMA literal prices, rep-state on best path) + fast greedy mode,
grammar v3 (tiered length, pos-slot offset + aligned low bits,
rate-5 tables, hash6/hash4 finder). Optimal ratio >= lzma6 on
SciFact 8 KB-1 MB, tied on docs 64-256 KB, ~2x slower encode;
fast mode lzma6-class encode speed, ratio below. Joint gate not
passed broadly: ARCHIVAL stays lzma, neural-arith candidate
explicit-only. Bit-exact Python reference, v1/v2 legacy decode.
199 tests (9 new v3). A/B evidence in NEURAL_CODEC_RESEARCH.md,
tables in BENCHMARKS.md.

## v0.7.0 CaSPAC decode-fast modes (2026-12-25)
CaSPAC (Causal Snapshot-Priced Adaptive-Correction): causal
encoder-only price snapshots + EMA correction (v3/v4), causal
CDF snapshots with zero stored bytes + 4096-symbol correction
rebuilds (v5 rANS), accelerated DP (tries 32, dominant-match
finder skip), matched-literal trees + dedicated decoder (v4).
Modes optimal/balanced/fast/decode-fast/accel are the measured
Pareto frontier; triple gate (ratio+encode+decode vs lzma6)
not passed by any mode, ARCHIVAL stays lzma. Bit-exact Python
reference (`neural_arith4.py`), v1-v5 legacy decode, corruption
refusal tests. 206 tests (7 new v4/v5). KVTC test fixture made
independent of mutable docs. Design/ablation in
NEURAL_CODEC_RESEARCH.md, tables in BENCHMARKS.md.

## v0.8.0 — neural-arith v6 unified mode (2026-12-26)
Unified mode shipped (format v6, default neural): accelerated
optimal DP + matched-literal trees + binary rANS. Triple gate
vs lzma6 not passed broadly (ratio/decode gaps measured in
BENCHMARKS.md); ARCHIVAL stays lzma. Rejected mechanisms with
measurements in NEURAL_CODEC_RESEARCH.md v0.8.0.

## v0.9.0 — neural-arith v7 BWT+SA hybrid (2026-12-26)
Unified v7 shipped (format 7, default neural): SA-IS shared
suffix array, BWT+MTF/RLE snapshot-CDF rANS with LF
checkpoints, SA-candidate DP token-symbol rANS, sampled
longest-match screening. lzma6 reframed as basement benchmark
with parity/superiority gate tiers in code; lzma9e/bz2-9/
zstd19 ceiling rows added. Encode soars 2.6-4.4x, SciFact
ratio soars 256 KB/1 MB, docs ratio parity-class, decode
parity-class 64 KB only; superiority gate not passed broadly,
ARCHIVAL stays lzma. Ablations/citations in
NEURAL_CODEC_RESEARCH.md v0.9.0, tables in BENCHMARKS.md.

## v0.10.0 — neural-arith v8 clustered-CDF BWT + LZP (2026-12-26)
Unified v8 shipped (format 8, default neural): two-pass
clustered CDF tables (W128, K=1/4/8 by nsyms, integer
cross-entropy clustering, 6-bit quanta, 3-bit selectors),
screened LZP+BWT path (transformed <90% of input, actual-size
choice; ablation ratio-neutral on text, wins repetitive),
SA-candidate LZ path retained, cheaper decode (alias lookup,
8-stream unrolled rANS, SIMD inverse MTF, packed LF chains).
Encode 2.3-3.3x lzma6, SciFact ratio +2.8/+5.0/+7.8%, docs
ratio +0.3/+0.4%, decode 1.46-1.57x at 64 KB, 1.0-1.2x
larger; parity passes >=64 KB both corpora, superiority not
broadly, ARCHIVAL stays lzma, 0.10.0 not 1.0.0. Autopoietic
viability + inheritance prototype (viable, ratio-neutral,
~4x less clustering time) + evolved-quanta drop + honest 3x
bounds in docs/AUTOPOIETIC_CODEC.md. Ablations in
NEURAL_CODEC_RESEARCH.md v0.10.0, tables in BENCHMARKS.md.

## v0.11.0 — neural-arith v9: inheritance + fused tokens + immune dictionary (2026-12-26)
Three commissioned levers integrated: (1) inheritance —
cluster-prototype genes reproduced across segments, mutation
via boosted K, selection by measured bits vs cold (encoder-only,
decoder needs no genes); (2) decode symbolization redesign —
fused (run-class x literal-class) tokens, alphabet 308,
~0.39 tokens/byte vs ~0.60 symbols/byte, factorized clustered
CDFs, packed alias rANS, two-pass decode, 16 LF chains;
(3) immune-memory dictionary at fabric level — tenant-isolated
versioned antibody dictionary (excerpt + substring entries,
fitness=bits saved, apoptosis prune, provenance/epistemic
metadata), dictionary-primed LZ path with id+version in
segment header, missing/mismatched dictionary refused, API/CLI
train/report/prune, consolidation integration, migration 005.
Measured: superiority gate passes nowhere (decode 1.25x
binding miss, docs ratio second); SciFact ratio +2.5/+4.6/
+7.2%, encode 1.9-3.3x; held-out dictionary savings -15.7%
stored bytes. ARCHIVAL stays lzma, 0.11.0 not 1.0.0.
Tables/ablations in BENCHMARKS.md v0.11.0.

## v0.12.0 — deployment preparation (2026-12-26)
Ranked codec architecture vs basement/ceiling benchmarks; profile
defaults to unified v9 + immune dictionary (ARCHIVAL lzma per
gate); screening cost-bound defect fix (repetitive unified encode
0.81 -> 4.82 MB/s); native/registry caching; deploy dry-run;
compose env passthrough; Stephen runbook + security checklist;
load/backup drills measured. Next codec round later today per
Stephen; deployment awaits CI paste + host/domain/keys.

## v0.14.0 — entropy-minimized ctx-BWT v10 + cyclic logic (2026-12-26)
Diagnosis: raw header was the redundancy; v9 fused tokens lose
ratio vs v8 ctx symbols. v10 entropy-coded header + tuned
clusters; docs ratio +1.59/+2.35% vs lzma6 (was ~-0.1%),
SciFact +3.66/+6.03/+8.67%, encode 2.0-2.8x, decode medians
below 1.25x this round. Cyclic dictionary priming converges
~-9% cumulative. Gate not broad; ARCHIVAL stays lzma; 0.14.0.

## v0.15.0 — fused-ctx BWT v11 decode lever + peak preservation (2026-12-26)
Profiled v10 decode (MTF 38%, rANS 34%, LF walk 14%, LF build
10%, header 4%). Native ctx decoder sped up in place (fused
window decode+expansion, SIMD MTF head, uint8 L); v11 fused
tokens (finer classes, entropy-coded header, 14-bit rANS,
two-level alias) match ctx ratio within 0.01-0.11% at 256 KB
with decode medians around 1.25x lzma6 (VM variance). Ctx path
preserved as explicit mode + actual-size candidate <64 KB.
Gate not broad; ARCHIVAL stays lzma; 0.15.0.
