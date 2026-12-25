# MCA-X Memory Fabric (MXMF) — v0.4.0

Adaptive multidimensional cognitive memory, compression, storage,
retrieval & optimization infrastructure, as a **native extension** of
MCA-X. Canonical records/vectors are never overwritten by lossy
derivatives; every object carries its epistemic/temporal/provenance
envelope through compression, tiering and consolidation. Audit and
integration assessment: [MXMF_AUDIT.md](MXMF_AUDIT.md). Measured
numbers: [BENCHMARKS.md](BENCHMARKS.md#mxmf-benchmark-v040--real-corpus).
Reproduce: `python3 -m mca_x.mxmf.benchmark`.

## Architecture

```
MCA-X reasoning / domain intelligence / multidimensional memory
        |  (existing APIs unchanged)
Unified Memory Access  /api/v1/mxmf/*  +  mca-x mxmf CLI
        |
MXMF core (fabric.py) — object lifecycle, selective retrieval, integrity
  ACMM (acmm.py)      — explainable priority scoring, tier placement
  MMI manifest        — metadata-only search, zero decompression
  CCO (codecs.py)     — codec registry + policy engine
  MCE consolidation   — exact dedup, near-dup report, derivatives, archival
  Specialized         — vector derivatives, KV cache boundary,
                        model artifacts, neural archival (experimental)
        |
Tiered segments: SQLite mxmf_* tables + filesystem content-addressable
segments (tenant-scoped ids, refcounted, integrity-verified on read)
```

## Memory object

`object_id, schema_version, tenant/domain, memory_type, importance,
access stats, retention_policy, fidelity_requirement
(exact|high|balanced|archival), canonical_object, derived_from,
security_class, compression{codec,version,profile,lossy,params,ratio},
storage{tier,segment_id,offset,length,encrypted},
integrity{sha256,verified}, envelope{epistemic, temporal, provenance
(append-only derivation), entities, relationships, …}, object_hash`.
Validation rejects lossy-on-exact and lossy-canonical objects.

## Tiers (logical, one physical store)

| Tier | Role | Default codec |
|---|---|---|
| T0 | active in-process cache overlay (bounded LRU) | decoded |
| T1 | hot persistent | zlib-fast |
| T2 | warm compressed | profile codec (structured-json/zstd/…) |
| T3 | cold | lzma |
| T4 | deep archive | lzma-9 + integrity manifest |

ACMM priority = explainable weighted score (importance, uniqueness,
access frequency, recency, domain relevance, fidelity, retention,
provenance, security, size/reconstruction cost) with configurable
weights + domain overrides. Age alone never demotes: importance ≥0.9
canonical and legal-hold objects stay T1. Promotion/demotion/archival/
restoration/recompression are atomic (new segment first, row swap);
interrupted migration leaves the object readable (fault-injection
tested).

## Codec registry & policy

Real codecs: identity, zlib, gzip, bz2, lzma, structured-json (columnar
transform, byte-exact), delta, zstd (extra or system binary), openzl
(optional extra), vector-quant (lossy, derivatives only). Each declares
licence, data types, lossiness, platforms, hardware, complexity,
reconstruction needs, limitations, compatibility. Policy: exact
fidelity ⇒ lossless only (enforced); unknown data ⇒ safe lossless
fallback; stacking only inside named profiles; codec name+version+
params persisted per segment for historical decode. Deployment
profiles: RESPONSIVENESS / BALANCED / DENSITY / LOW-POWER-EDGE
(S24 FE-class: deferred compression, thermal/battery-aware flags) /
ARCHIVAL — select with `MXMF_PROFILE`.

## Selective retrieval & consolidation

Manifest search filters domain/entity/epistemic/temporal/type/text on
metadata with **zero segment decompression**; `get` decodes exactly one
segment (read counters in tests), verifies SHA-256, returns data +
provenance + citation, and records access/latency metrics. Archived
MCA-X records retrieve back into reasoning context as compact cited
evidence lines, envelope intact.

Consolidation: exact dedup (content-addressable, tenant-scoped),
MinHash near-duplicate **report-only** (never auto-merge), semantic
grouping, INFERRED summary derivatives linked to canonicals, archival
of low-priority objects — auditable and reversible; originals remain
accessible.

## Security

Tenant isolation in storage and compression (tenant-scoped segment ids,
no shared dictionaries across tenants — tested); object-level integrity
hashes; audit log; optional encryption at rest via `cryptography`
Fernet (`MXMF_ENCRYPT=1` + `MXMF_ENCRYPTION_KEY`, compress-then-encrypt,
per-segment; fail-closed if requested but unavailable; never custom
crypto). Same auth/RBAC/tenant rules as the rest of the API.

## Predictive retrieval & observability

Bounded prefetch from access history + domain context, hard budget,
hit-rate tracking, auto-disable below threshold (tested). Prometheus:
`mca_x_mxmf_objects{tier}`, stored/raw bytes, compression ratio overall
and by codec, counters (puts, retrievals, segment reads, dedup hits,
promotions/demotions, consolidations, integrity failures, T0 hits),
T0 cache size. Alert conditions: integrity_failures > 0, codec decode
errors, stored_bytes growth without object growth, retrieval latency
counter slope, prediction hit-rate collapse (auto-disable event).

## Honest status per technology

| Technology | Status in v0.4.0 |
|---|---|
| OpenZL | **Real, optional**: BSD; wheel 0.3.0 verified round-trip in venv; `pip install 'mca-x[openzl]'`; capability-detected with honest fallback |
| TurboQuant | **Style adapter only**: no official implementation exists; random-rotation scalar quantization, measured recall gates, derivatives only |
| KVTC | **Unavailable**: needs model-side KV/PCA calibration; local KV cache-boundary infrastructure shipped, labelled not-KVTC |
| ZipLLM/BitX | **Principle implementation**: chunk dedup + XOR-delta + lossless, byte-exact; not the ZipLLM system |
| Neural arithmetic coding | **Experimental, disabled**: interface + requirements documented; no fake implementation |
| zstd | Real via extra or system binary |
| Postgres MXMF backend | DDL shipped (`003_mxmf.sql`); backend next milestone — endpoints error clearly on pg profile |

## API / CLI

`POST|GET /api/v1/mxmf/objects`, `GET|DELETE /api/v1/mxmf/objects/{id}`,
`POST /api/v1/mxmf/objects/{id}/tier`, `POST /api/v1/mxmf/search`,
`POST /api/v1/mxmf/consolidate`, `POST /api/v1/mxmf/archive-record`,
`POST /api/v1/mxmf/predict`, `GET /api/v1/mxmf/codecs`,
`GET /api/v1/mxmf/metrics`. CLI: `mca-x mxmf
codecs|metrics|list|put-file|get|move|search|consolidate|archive-record|benchmark`.

## Rollback

`MemoryFabric.rollback()` drops `mxmf_*` tables; canonical MCA-X
records intact (tested). Segment files are retained for forensics.
