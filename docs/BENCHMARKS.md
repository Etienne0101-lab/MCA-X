# MCA-X Benchmarks — measured results

Reproduce: `python3 -m mca_x.benchmark` (add `--json` for machine output).
**Headline numbers come from the real-corpus evaluation below.** The
synthetic suites (v3/v2/v1) are mechanism/regression tests: they prove
the mechanisms work and catch regressions, and are labelled synthetic
everywhere — they are not real-world effect sizes.

## Real-corpus evaluation — BEIR SciFact (v0.3.0)

Real public IR dataset (SciFact: 5,183 scientific abstracts, 300 test
queries with human qrels; fetched at eval time by
`scripts/fetch_beir.py`, never committed; licence CC BY-NC 2.0).
Identical corpus/queries/top_k=5/context cap for both systems; both use
the same hashing embeddings (lexical — a trained embedding model would
raise both systems' lexical scores; MCA-X's structural metadata
advantages are independent of the embedding model). Baseline: plain
dense-vector RAG (bare vectors, cosine top-5, full-chunk context,
unguarded). MCA-X: full pipeline over metadata-carrying vectors.
Measured 2026-12-25, dev VM, Python 3.12:

| System | P@5 | R@5 | MRR | nDCG@5 | Citation cov. | Unsupported | Mean ctx tokens | Metadata complete | Stale-hit | p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain dense-vector RAG | 0.020 | 0.096 | 0.073 | 0.077 | 0.000 | 0.000 | 1,868.4 | 0.000 | 0.000 | ~85 ms |
| **MCA-X** | **0.133** | **0.612** | **0.526** | **0.540** | **1.000** | **0.000** | **278.1** | **1.000** | **0.000** | ~105 ms |

Honest readings: plain dense is **faster** per query; unsupported and
stale-hit rates are 0 for both because SciFact records are all
OBSERVED/sourced with no expired/contradicted entries (those mechanisms
are exercised by the synthetic suites). MCA-X's recall/precision win
here comes from hybrid BM25+semantic retrieval, reranking and compact
evidence — not from metadata filtering, which this corpus cannot test.
Reproduce: `python3 scripts/fetch_beir.py scifact /tmp/eval-data &&
python3 -m mca_x evaluate --corpus /tmp/eval-data/scifact/corpus.jsonl
--queries /tmp/eval-data/scifact/queries.jsonl
--qrels /tmp/eval-data/scifact/qrels/test.tsv`. The harness accepts any
operator corpus in BEIR format.

## Benchmark v3 — metadata-carrying vectors vs plain dense-vector RAG (synthetic mechanism test)

Same synthetic 280-record/40-query corpus as v2. Baseline: the *same*
hashing embeddings as bare vectors, cosine top-5, full-chunk context,
unguarded, no metadata. MCA-X: metadata-carrying vector retrieval.
Measured 2026-12-25:

| System | P@5 | R@5 | MRR | Multi-hop | Citation cov. | Unsupported | Mean ctx tokens | Metadata complete | Stale-hit | p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain dense-vector RAG | 0.065 | 0.163 | 0.091 | 0.000 | 0.000 | 0.733 | 208.4 | 0.000 | 0.460 | ~4.4 ms |
| **MCA-X metadata vectors** | **0.400** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **165.2** | **1.000** | **0.000** | ~10.6 ms |

Plain dense wins on latency only. 46% of its hits are expired or
contradicted records it cannot distinguish; MCA-X excludes them from
the carried envelope before ranking.

## Benchmark v2 — MCA-X vs conventional RAG (v0.2.0, synthetic mechanism test)

**Methodology (scientific-integrity rules).** Identical deterministic
corpus, identical queries, identical `top_k=5`, identical context-token
cap (4000) for every system. The baseline is conventional flattened-chunk
RAG: BM25 over content text only, full-chunk context, no domain /
epistemic / temporal / graph metadata, and an unguarded answer path that
asserts its top chunks with no epistemic check and no citations. It sees
exactly the same content text MCA-X sees. MCA-X may win only through its
structured metadata and mechanisms: domain gating, structured reranking
(domain confidence, entity match, epistemic weights, temporal validity,
provenance completeness), hypergraph record expansion into the ranking,
MMR near-duplicate suppression, compact cited evidence context with
adaptive selection, and the unsupported-conclusion guard.

**Corpus.** 280 records across the 14 seeded domains, 40 queries with
ground-truth relevant record IDs (7 factual, 7 temporal, 6 causal,
10 multi-hop, 5 cross-domain, 5 contradiction-prone). Each topic has true
evidence plus realistic distractors that content alone cannot distinguish
from evidence: same keywords in the wrong domain, an expired/superseded
version, a hypothetical near-match, a contradicted near-match, and a
verbose near-duplicate copy. Multi-hop topics place the answer record
behind a hyperedge with near-zero lexical overlap to the query.
Reference date for temporal validity: 2026-06-01.

**Measured run (2026-12-25, CPU, Python 3.12).** Latency is
machine-dependent; quality metrics are deterministic.

| System | P@5 | R@5 | MRR | nDCG@5 | Multi-hop acc. | Citation coverage | Unsupported rate | Mean ctx tokens | p50 |
|---|---|---|---|---|---|---|---|---|---|
| Conventional RAG baseline | 0.200 | 0.500 | 0.200 | 0.237 | 0.000 | 0.000 | 0.667 | 216.8 | ~8.8 ms |
| **MCA-X** | **0.400** | **1.000** | **1.000** | **0.980** | **1.000** | **1.000** | **0.000** | **165.2** | ~5.1 ms |
| Ablation: no domain gating | 0.370 | 0.925 | 1.000 | 0.918 | 0.500 | 1.000 | 0.000 | 243.5 | ~14.8 ms |
| Ablation: no hypergraph expansion | 0.350 | 0.875 | 1.000 | 0.901 | 0.000 | 1.000 | 0.000 | 154.1 | ~3.0 ms |
| Ablation: no epistemic/temporal filtering | 0.375 | 0.938 | 0.492 | 0.588 | 0.600 | 1.000 | 0.000 | 153.6 | ~3.8 ms |
| Ablation: no compact context | 0.400 | 1.000 | 1.000 | 0.980 | 1.000 | 1.000 | 0.000 | 454.3 | ~3.1 ms |

The five target demonstrations, measured:

1. **Better retrieval precision** — P@5 0.400 vs 0.200 (the maximum
   possible here is 0.400: 2 relevant records per query in a top-5),
   with recall 1.000 vs 0.500, so precision is not bought by returning
   less evidence.
2. **Stronger provenance** — citation coverage 1.000 vs 0.000: every
   asserted MCA-X claim cites a record ID and source ID; the baseline's
   flattened chunks carry no provenance into context or answer. (This is
   structural by design — the metadata exists in MCA-X and is discarded
   by flattened-chunk RAG — and is reported as such, not as a learned
   improvement.)
3. **Fewer unsupported conclusions** — unsupported-conclusion rate 0.000
   vs 0.667: two-thirds of the baseline's asserted claims rest on
   hypothetical, contradicted, or expired records; the MCA-X guard
   asserts only VERIFIED/OBSERVED sourced evidence, qualifies INFERRED,
   flags the rest, and abstains when nothing is assertable.
4. **Improved multi-hop reasoning** — multi-hop accuracy 1.000 vs 0.000:
   the answer records share almost no vocabulary with the query, so
   lexical retrieval cannot surface them; hypergraph expansion into the
   ranking does. Removing expansion drops it back to 0.000.
5. **Lower token consumption** — mean context 165.2 vs 216.8 tokens at
   the same top-k and cap, despite MCA-X returning more relevant
   evidence. Compact cited evidence lines (claim sentence + status +
   source + validity) with adaptive selection replace full chunks;
   removing compact context raises MCA-X to 454.3 tokens.

**Ablations** attribute the gains: domain gating contributes precision /
recall / multi-hop / tokens; hypergraph expansion contributes all of the
multi-hop accuracy; epistemic/temporal filtering contributes ranking
quality (MRR 1.000 → 0.492 without it); compact context contributes the
token reduction. (Two ablations show slightly *lower* token means than
full MCA-X because adaptive context selection admits fewer assertable
lines when evidence is missing — fewer tokens for worse evidence is not
a win, which is why tokens are always reported next to recall.)

**Model independence** is tested, not asserted: the identical evidence
bundle and context are served through the local extractive adapter and a
stub OpenAI-compatible adapter, with memory counts unchanged
(`tests/test_benchmark_v2.py::TestAdapterSwapModelIndependence`). The
cognitive infrastructure evolves independently of the model underneath
it — swapping the LLM changes generation, not memory, retrieval,
provenance, or validation.

**Caveats.** This is a deterministic *synthetic* corpus with controlled
distractors. It demonstrates that the mechanisms produce the claimed
effects under the conditions they were designed for; it does **not**
establish real-world retrieval quality, and the effect sizes will differ
on natural corpora. The baseline is BM25 keyword RAG — a dense-vector
RAG baseline with a trained embedding model would score higher on
lexical-overlap queries (though it would still lack epistemic/temporal/
provenance metadata unless explicitly built to carry it). The next
benchmark milestone is a natural corpus with held-out queries and a
vector-RAG comparator, reported whichever way it lands.

## Benchmark v1 — seeded smoke (regression)

Identical seeded dataset (14 domains, 9 entities, 12 records,
3 hyperedges), 8 queries, relevance by seeded predicate labels.

| System | P@5 | R@5 | MRR | nDCG@5 | Evidence coverage | p50 |
|---|---|---|---|---|---|---|
| Naive RAG baseline | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 | ~0.6 ms |
| MCA-X | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 | ~0.9 ms |

The v1 set is too small and clean to discriminate — the systems tie, as
they did in v0.1.0. It is retained as a mechanics regression smoke
(domain gating, hybrid scoring, temporal filtering, hypergraph
expansion, contradiction/schema/provenance checks), not as quality
evidence. Structural checks: multi-hop traversal from `app_a` 4 nodes;
causal path `dep_x → vuln_1` found; temporal `as_of` filter respected;
cross-domain shared entity `dep_x`; contradiction and schema-rejection
probes pass; provenance completeness 1.000.

## MXMF benchmark (v0.4.0) — real corpus

Reproduce: `python3 -m mca_x.mxmf.benchmark`. Real data: MCA-X's own
documentation corpus (12 docs, 63483 bytes;
records-JSON payload 26283 bytes; 59
embedding chunks, hashing embeddings of real doc text — lexical, so
absolute recall would move with a trained model; method and ratios are
the point). Measured 2026-12-25, dev VM, Python 3.12, peak RSS
48.0 MB.

Codecs on records-JSON payload (lossless, byte-exact round-trip):

| Codec | Ratio | Encode ms | Decode ms | Exact |
|---|---|---|---|---|
| bz2 | 2.669 | 3.452 | 1.539 | True |
| delta | 2.039 | 4.115 | 3.412 | True |
| gzip | 2.517 | 1.184 | 0.133 | True |
| identity | 1.0 | 0.0 | 0.0 | True |
| lzma | 2.628 | 9.526 | 0.872 | True |
| openzl | unavailable in base env (optional extra) | | | |
| structured-json | 2.517 | 1.659 | 0.462 | True |
| zlib | 2.519 | 1.195 | 0.141 | True |
| zstd | 2.426 | 6.424 | 5.017 | True |

Honest readings: structured-json ≈ zlib here because record *content*
dominates the payload; its columnar transform wins only where key/enum
repetition dominates. lzma/bz2 win ratio at encode-time cost. zstd via
system binary pays subprocess overhead (python extra is faster). OpenZL
verified separately in a venv (wheel 0.3.0, ratio 2.44 on
BENCHMARKS.md, exact round-trip); absent in base env, reported
unavailable, never faked.

Vector derivatives (TurboQuant-style, canonical vectors preserved):

| Profile | Recall@10 vs full | RMSE | Ratio |
|---|---|---|---|
| full | 1.0 | 0.0 | 1.0 |
| high | 0.9966 | 0.001034 | 4.0 |
| balanced | 0.9153 | 0.016867 | 8.0 |
| density | 0.8 | 0.035864 | 10.667 |
| archival | 0.5814 | 0.085288 | 16.0 |

Deployment profiles (12 doc objects, selective retrieval, integrity
verified for all):

| Profile | Ratio | Retrieval p50 ms | CMD objects/MB | Tiers |
|---|---|---|---|---|
| RESPONSIVENESS | 1.9517 | 0.289 | 368.99 | {'T1': 12} |
| BALANCED | 1.9517 | 0.289 | 368.99 | {'T1': 12} |
| DENSITY | 2.0214 | 0.511 | 382.17 | {'T2': 12} |
| LOW-POWER-EDGE | 1.9517 | 0.299 | 368.99 | {'T1': 12} |
| ARCHIVAL | 2.0214 | 0.504 | 382.17 | {'T3': 12} |

CMD (Cognitive Memory Density) operational definition:
verified-retrievable objects × provenance completeness × relationship
preservation × retrieval coverage / stored MB — a comparative metric
across profiles, factors measured in [0,1]. KV cache boundary
(2048×64 float arrays, 4-bit): ratio 8.0 —
local cache-boundary infrastructure, explicitly not KVTC.


## v0.5.0 build-out measurements (2026-12-25, dev VM, Python 3.12)

Corpus now 15 docs / 86,325 bytes; records-JSON 32,988 bytes; 80
embedding chunks. Reproduce: `python3 -m mca_x.mxmf.benchmark [--json]`.

### Neural arithmetic coding vs classical (identical 8 KB real-doc sample)

| Codec | Ratio | Encode ms | Decode ms | Exact |
|---|---|---|---|---|
| neural-arith | 2.072 | 2,320 | 2,529 | True |
| bz2 | 2.087 | 1.6 | 0.5 | True |
| lzma | 2.028 | 3.2 | 0.3 | True |
| zlib | 2.006 | 0.3 | 0.04 | True |
| zstd | 1.948 | 5.9 | 4.2 | True |

Honest reading: the small online neural model beats lzma/zstd/zlib on
ratio and nearly matches bz2, at roughly 700× lzma's encode cost.
That is why it is experimental-archival and explicit-only: archival
objects where ratio matters and latency does not. Input capped at
256 KiB/object, chunked at 32 KiB, SHA-256 verified on decode.

### KVTC algorithm components (doc-embedding K/V, dim 64, basis counted)

Hashing embeddings are near-isotropic, so PCA gains are a floor, not a
model-KV claim. Attention error = relative Frobenius error of
softmax(QKᵀ/√d)V before vs after K/V compression (16 queries).

| Tokens | Profile | Ratio | Attn rel. Frobenius | Mean output cosine | K RMSE |
|---|---|---|---|---|---|
| 128 | high | 1.417 | 0.0110 | 0.99994 | 0.0044 |
| 128 | balanced | 1.558 | 0.0389 | 0.99928 | 0.0112 |
| 128 | density | 1.637 | 0.1095 | 0.99471 | 0.0245 |
| 128 | archival | 1.726 | 0.5383 | 0.90221 | 0.0678 |
| 256 | high | 2.231 | 0.0166 | 0.99986 | 0.0031 |
| 256 | balanced | 2.626 | 0.0543 | 0.99855 | 0.0130 |
| 256 | density | 2.848 | 0.0975 | 0.99525 | 0.0286 |
| 256 | archival | 3.162 | 0.4441 | 0.91433 | 0.0857 |

Basis storage dominates at 128 tokens; ratio improves as tokens grow
and the basis amortizes. Archival (2 bits/coefficient) attention error
is large on isotropic vectors — labelled, not hidden.

### Tensor / HDC (promoted, measured)

Tensor 64×32 doc-embedding matrix: int8 RMSE 0.00094 at 8.0×;
low-rank-8 RMSE 0.083 at 2.64×; low-rank-2 RMSE 0.113 at 10.56×.
HDC dim 2048, 200 symbols: max pairwise |similarity| 0.084 (sample),
10%-bit-noise cleanup recovers the symbol, bundle member similarity
decays 1.0 (k=2) → 0.28 (k=32). Approximate by construction;
authoritative records stay in the store.

### Scale (3,000 records / 1,000 fabric objects, real doc chunks)

| Path | p50 | Note |
|---|---|---|
| Manifest search (SQL indexed filters) | 1.96 ms | 20 hits, zero decompression |
| Vector search (exact bounded materialization) | 164 ms | 3,000 scanned, 8 envelopes materialized; top-8 identical to brute force (tested) |
| Retrieval (domain-gated + rerank) | 48.9 ms | candidate prefilter 300 |
| Prefilter exactness | top-8 overlap 0.875 vs no-prefilter brute force | measured, not assumed exact |

Vector search on SQLite is an exact O(n) scan with O(top_k) envelope
materialization; Postgres uses pgvector HNSW. >~100k records/tenant
remains unbenchmarked on SQLite — use the Postgres profile.

## v0.6.0 neural-arith v2 codec parity (2026-12-25, dev VM)

Corpus: SciFact title+text concatenated (7,783,564 bytes, distinct
real text; dataset not redistributed). Identical inputs, median of 5
with warmup, exact round-trip verified for every row. Reproduce:
`MCA_X_BENCH_CORPUS=<scifact-text> python3 -m mca_x.mxmf.benchmark --codec-parity`
(native accelerator built via `python3 scripts/build_native.py`;
peak RSS 75 MB). Design/research: `docs/NEURAL_CODEC_RESEARCH.md`.

| Size | Codec | Ratio | Encode ms | Encode MB/s | Decode MB/s |
|---:|---|---:|---:|---:|---:|
| 8 KB | neural-arith v2 | 2.457 | 3.9 | 2.10 | 2.41 |
| 8 KB | lzma6 | 2.453 | 3.4 | 2.43 | 34.5 |
| 8 KB | lzma1 | 2.362 | 0.9 | 9.37 | 51.7 |
| 8 KB | bz2 | 2.494 | 1.7 | 4.70 | 25.2 |
| 8 KB | zstd3 (CLI) | 2.369 | 5.9 | 1.40 | 1.92 |
| 64 KB | neural-arith v2 | 2.877 | 23.0 | 2.85 | 3.31 |
| 64 KB | lzma6 | 2.966 | 25.3 | 2.59 | 31.3 |
| 64 KB | lzma1 | 2.763 | 6.7 | 9.75 | 34.1 |
| 64 KB | bz2 | 3.089 | 7.6 | 8.62 | 19.6 |
| 64 KB | zstd3 (CLI) | 2.662 | 7.0 | 9.39 | 14.3 |
| 256 KB | neural-arith v2 | 3.113 | 91.0 | 2.88 | 5.28 |
| 256 KB | lzma6 | 3.291 | 124.2 | 2.11 | 40.6 |
| 256 KB | lzma1 | 2.946 | 26.7 | 9.82 | 37.0 |
| 256 KB | bz2 | 3.476 | 28.9 | 9.08 | 18.8 |
| 256 KB | zstd3 (CLI) | 2.831 | 10.1 | 25.9 | 46.2 |
| 1 MB | neural-arith v2 | 3.378 | 519 | 2.02 | 5.63 |
| 1 MB | lzma6 | 3.683 | 745 | 1.41 | 47.2 |
| 1 MB | lzma1 | 3.108 | 126 | 8.34 | 40.6 |
| 1 MB | bz2 | 3.832 | 126 | 8.30 | 15.5 |
| 1 MB | zstd3 (CLI) | 2.997 | 22 | 46.9 | 96.6 |

Honest verdict: **single-thread encode-time parity with lzma preset
6 is met at 64 KB and above** (neural-arith v2 encodes 1.1–1.5×
faster; 8 KB is overhead-dominated and ~15% slower). **Ratio parity
is not met**: v2 trails lzma6 ratio by ~3% (64 KB) to ~8–9%
(256 KB–1 MB), and bz2 beats both on ratio+speed on this corpus.
Decode is far slower than lzma decode (adaptive context mixing).
Parallel block encoding (1 MiB blocks, output identical to serial):
at 4 MB, 2 workers 1,739 ms vs serial 2,198 ms on this VM (1.5
shared CPUs); 4 workers were slower — host scaling unproven.
ARCHIVAL therefore stays on lzma; neural-arith v2 is the gated
candidate (`codecs.neural_archival_gate`), explicit-request only.
Next ratio lever, identified by token-cost profiling: price-based
optimal parsing + richer offset/length contexts.

## v0.7.0 neural-arith v3 optimal parser (2026-12-25, dev VM)

Identical harness/corpora as v0.6.0 (`--codec-parity`, median of 5
with warmup, exact round-trip verified every row, single-thread
unless labelled parallel; parallel row is one 1 MiB block at these
sizes, so it equals serial — block parallelism only engages above
1 MiB). Native accelerator built via `scripts/build_native.py`;
peak RSS 57 MB (docs) / 82 MB (SciFact). Design/A-B evidence:
`docs/NEURAL_CODEC_RESEARCH.md`.

Repo docs+code+tests corpus (795,718 distinct bytes; 1 MB row
skipped, corpus smaller than 1 MiB — stated, not padded):

| Size | Codec | Ratio | Encode ms | Encode MB/s | Decode MB/s |
|---:|---|---:|---:|---:|---:|
| 8 KB | neural-arith v2 greedy | 2.097 | 4.9 | 1.67 | 1.35 |
| 8 KB | neural-arith v3 fast | 2.082 | 4.5 | 1.84 | 2.54 |
| 8 KB | neural-arith v3 optimal | 2.086 | 4.7 | 1.76 | 2.55 |
| 8 KB | lzma6 | 2.090 | 3.3 | 2.51 | 42.6 |
| 8 KB | lzma1 / bz2 / zstd3 | 2.042 / 2.106 / 2.047 | 1.0 / 1.8 / 6.5 | 8.06 / 4.48 / 1.26 | 35.5 / 18.9 / 1.94 |
| 64 KB | neural-arith v2 greedy | 2.695 | 30.5 | 2.15 | 2.89 |
| 64 KB | neural-arith v3 fast | 2.693 | 26.3 | 2.50 | 4.51 |
| 64 KB | neural-arith v3 optimal | 2.752 | 59.1 | 1.11 | 4.14 |
| 64 KB | lzma6 | 2.747 | 25.4 | 2.58 | 32.0 |
| 64 KB | lzma1 / bz2 / zstd3 | 2.616 / 2.829 / 2.445 | 8.4 / 7.4 / 6.8 | 7.81 / 8.82 / 9.66 | 31.9 / 18.3 / 16.1 |
| 256 KB | neural-arith v2 greedy | 3.570 | 79.9 | 3.28 | 5.17 |
| 256 KB | neural-arith v3 fast | 3.586 | 77.2 | 3.40 | 7.83 |
| 256 KB | neural-arith v3 optimal | 3.725 | 189.3 | 1.38 | 7.45 |
| 256 KB | lzma6 | 3.726 | 107.3 | 2.44 | 44.7 |
| 256 KB | lzma1 / bz2 / zstd3 | 3.411 / 3.743 / 3.128 | 22.5 / 26.4 / 9.9 | 11.64 / 9.94 / 26.57 | 42.0 / 21.3 / 42.7 |

SciFact title+text corpus (7,783,564 bytes, distinct real text):

| Size | Codec | Ratio | Encode ms | Encode MB/s | Decode MB/s |
|---:|---|---:|---:|---:|---:|
| 8 KB | neural-arith v2 greedy | 2.457 | 4.0 | 2.07 | 2.31 |
| 8 KB | neural-arith v3 fast | 2.440 | 3.2 | 2.59 | 3.40 |
| 8 KB | neural-arith v3 optimal | 2.457 | 4.1 | 2.00 | 3.40 |
| 8 KB | lzma6 | 2.453 | 3.4 | 2.41 | 60.0 |
| 8 KB | lzma1 / bz2 / zstd3 | 2.362 / 2.494 / 2.369 | 0.9 / 1.6 / 5.2 | 9.03 / 5.11 / 1.56 | 52.9 / 23.3 / 3.7 |
| 64 KB | neural-arith v2 greedy | 2.877 | 22.2 | 2.95 | 3.56 |
| 64 KB | neural-arith v3 fast | 2.905 | 21.6 | 3.03 | 5.28 |
| 64 KB | neural-arith v3 optimal | 2.991 | 39.2 | 1.67 | 5.15 |
| 64 KB | lzma6 | 2.966 | 25.4 | 2.58 | 35.6 |
| 64 KB | lzma1 / bz2 / zstd3 | 2.763 / 3.089 / 2.662 | 6.5 / 7.7 / 6.4 | 10.11 / 8.51 / 10.18 | 33.5 / 19.4 / 15.0 |
| 256 KB | neural-arith v2 greedy | 3.113 | 85.9 | 3.05 | 5.28 |
| 256 KB | neural-arith v3 fast | 3.172 | 87.3 | 3.00 | 7.35 |
| 256 KB | neural-arith v3 optimal | 3.322 | 202.5 | 1.29 | 6.66 |
| 256 KB | lzma6 | 3.291 | 134.1 | 1.96 | 40.5 |
| 256 KB | lzma1 / bz2 / zstd3 | 2.946 / 3.476 / 2.831 | 27.2 / 29.1 / 10.3 | 9.62 / 8.99 / 25.52 | 35.7 / 18.4 / 46.1 |
| 1 MB | neural-arith v2 greedy | 3.378 | 535.2 | 1.96 | 7.28 |
| 1 MB | neural-arith v3 fast | 3.465 | 463.8 | 2.26 | 9.23 |
| 1 MB | neural-arith v3 optimal | 3.685 | 1485.7 | 0.71 | 8.02 |
| 1 MB | lzma6 | 3.683 | 663.5 | 1.58 | 46.9 |
| 1 MB | lzma1 / bz2 / zstd3 | 3.108 / 3.832 / 2.997 | 112.2 / 124.8 / 22.3 | 9.35 / 8.40 / 46.95 | 39.7 / 17.1 / 116.3 |

A/B contributions (256 KB, development measurements; final rows
above): v2 greedy -> v3 fast grammar 3.570->3.586 (docs),
3.113->3.172 (SciFact) at similar encode speed; v3 fast -> v3
optimal DP 3.586->3.725 (docs), 3.172->3.322 (SciFact) at ~2.4x
encode time. Within the grammar, measured individually: rate-5
adaptive tables +1.5-2% ratio (largest single grammar win),
4 KiB price segments vs 32 KiB +0.7-1.5%, aligned offset low bits
+0.3-0.4%, length-class offset slot contexts +0.2-0.3% at
256 KB, plain length contexts +0.2%, hash6 chain + dropping
mixer order-4/sparse-6 tables +0.1-0.2% and faster, EMA literal
prices (shift 3) +0.1%. Rejected by measurement: hash3 short
matches (-0.4% ratio, much slower), short-rep token (neutral to
-0.1%), candidate reuse (-1 to -1.7% ratio), DP length subsets
(neutral), segments >4 KiB (stale prices), max-match 273
(neutral here, kept 1024 for repetitive data).

Gate verdict per size (`codecs.neural_archival_gate`, joint
ratio >= lzma6 AND encode <= lzma6, optimal mode): SciFact
ratio_pass at all four sizes, encode_pass at none; docs
ratio_pass at 64 KB only (256 KB is a 3.725 vs 3.726 tie within
noise, 8 KB overhead-dominated), encode_pass at none. Fast mode
is the mirror image: encode_pass at 64 KB+ both corpora,
ratio_pass at none. **The joint gate is not passed broadly, so
ARCHIVAL stays lzma**; neural-arith optimal is the named
candidate for ratio-critical explicit requests, fast mode for
speed-critical ones. bz2 still beats both on ratio+encode speed
on SciFact; decode remains far slower than lzma decode
(adaptive context mixing asymmetry, stated not hidden). VM
timing noise is material (shared CPUs); ratios are exact,
encode times are medians.

## v0.7.0 CaSPAC decode-fast modes (2026-12-25, dev VM)

CaSPAC (Causal Snapshot-Priced Adaptive-Correction) adds format
v4 (matched-literal adaptive trees; fast/balanced modes) and v5
(causal-snapshot rANS, zero snapshot bytes, correction rebuilds
every 4096 symbols; decode-fast/accel modes). Design, ablation,
complexity: `docs/NEURAL_CODEC_RESEARCH.md`. Identical harness
(`--codec-parity`, median of 5 with warmup, exact verified,
single-thread; parallel row equals serial at <=1 MiB, one block).
Peak RSS 58.7 MB (docs) / 82.3 MB (SciFact). VM timing noise is
material; ratios exact, speeds medians. Docs corpus is the repo
snapshot at benchmark time (860,889 distinct bytes; 1 MB skipped,
corpus smaller — stated, not padded; exact reproduction drifts
as docs/code change).

Repo docs+code+tests corpus:

| Size | Codec | Ratio | Encode MB/s | Decode MB/s |
|---:|---|---:|---:|---:|
| 8 KB | neural-arith-v3-optimal | 2.086 | 1.73 | 2.48 |
| 8 KB | neural-arith-v4-balanced | 2.060 | 3.59 | 21.17 |
| 8 KB | neural-arith-v4-fast | 2.044 | 6.25 | 18.37 |
| 8 KB | neural-arith-v5-decode-fast | 1.573 | 5.99 | 23.55 |
| 8 KB | neural-arith-v5-accel | 1.588 | 3.92 | 24.23 |
| 8 KB | lzma6 | 2.090 | 2.53 | 41.86 |
| 8 KB | lzma1 | 2.042 | 8.64 | 32.40 |
| 8 KB | bz2 | 2.106 | 5.02 | 14.06 |
| 8 KB | zstd3-cli | 2.047 | 1.47 | 2.18 |
| 64 KB | neural-arith-v3-optimal | 2.764 | 1.70 | 4.53 |
| 64 KB | neural-arith-v4-balanced | 2.739 | 2.65 | 21.99 |
| 64 KB | neural-arith-v4-fast | 2.659 | 6.08 | 21.78 |
| 64 KB | neural-arith-v5-decode-fast | 2.451 | 6.20 | 31.99 |
| 64 KB | neural-arith-v5-accel | 2.519 | 3.06 | 31.53 |
| 64 KB | lzma6 | 2.763 | 2.69 | 32.13 |
| 64 KB | lzma1 | 2.624 | 9.65 | 32.14 |
| 64 KB | bz2 | 2.829 | 8.85 | 18.58 |
| 64 KB | zstd3-cli | 2.441 | 9.47 | 11.65 |
| 256 KB | neural-arith-v3-optimal | 3.652 | 1.32 | 6.78 |
| 256 KB | neural-arith-v4-balanced | 3.610 | 1.77 | 29.80 |
| 256 KB | neural-arith-v4-fast | 3.462 | 5.91 | 28.68 |
| 256 KB | neural-arith-v5-decode-fast | 3.313 | 5.83 | 43.13 |
| 256 KB | neural-arith-v5-accel | 3.414 | 2.38 | 40.12 |
| 256 KB | lzma6 | 3.651 | 2.42 | 43.35 |
| 256 KB | lzma1 | 3.347 | 11.10 | 41.10 |
| 256 KB | bz2 | 3.660 | 9.89 | 20.71 |
| 256 KB | zstd3-cli | 3.079 | 26.79 | 44.32 |

SciFact title+text corpus (7,783,564 bytes):

| Size | Codec | Ratio | Encode MB/s | Decode MB/s |
|---:|---|---:|---:|---:|
| 8 KB | neural-arith-v3-optimal | 2.457 | 1.97 | 3.52 |
| 8 KB | neural-arith-v4-balanced | 2.424 | 3.15 | 19.97 |
| 8 KB | neural-arith-v4-fast | 2.393 | 6.60 | 25.89 |
| 8 KB | neural-arith-v5-decode-fast | 1.824 | 6.61 | 27.73 |
| 8 KB | neural-arith-v5-accel | 1.853 | 3.85 | 29.38 |
| 8 KB | lzma6 | 2.453 | 2.26 | 42.48 |
| 8 KB | lzma1 | 2.362 | 10.05 | 55.29 |
| 8 KB | bz2 | 2.494 | 5.06 | 22.85 |
| 8 KB | zstd3-cli | 2.369 | 1.36 | 1.70 |
| 64 KB | neural-arith-v3-optimal | 2.991 | 1.40 | 5.16 |
| 64 KB | neural-arith-v4-balanced | 2.948 | 2.17 | 24.47 |
| 64 KB | neural-arith-v4-fast | 2.849 | 4.90 | 22.97 |
| 64 KB | neural-arith-v5-decode-fast | 2.655 | 5.71 | 34.80 |
| 64 KB | neural-arith-v5-accel | 2.741 | 2.58 | 35.37 |
| 64 KB | lzma6 | 2.966 | 2.43 | 35.13 |
| 64 KB | lzma1 | 2.763 | 9.63 | 31.60 |
| 64 KB | bz2 | 3.089 | 8.33 | 18.25 |
| 64 KB | zstd3-cli | 2.662 | 9.13 | 14.52 |
| 256 KB | neural-arith-v3-optimal | 3.322 | 1.12 | 6.26 |
| 256 KB | neural-arith-v4-balanced | 3.268 | 1.47 | 27.28 |
| 256 KB | neural-arith-v4-fast | 3.115 | 4.51 | 26.29 |
| 256 KB | neural-arith-v5-decode-fast | 3.032 | 4.36 | 41.39 |
| 256 KB | neural-arith-v5-accel | 3.158 | 1.63 | 38.08 |
| 256 KB | lzma6 | 3.291 | 1.92 | 41.04 |
| 256 KB | lzma1 | 2.946 | 10.14 | 37.82 |
| 256 KB | bz2 | 3.476 | 8.57 | 17.63 |
| 256 KB | zstd3-cli | 2.831 | 24.54 | 44.97 |
| 1 MB | neural-arith-v3-optimal | 3.685 | 0.67 | 6.59 |
| 1 MB | neural-arith-v4-balanced | 3.627 | 0.81 | 30.52 |
| 1 MB | neural-arith-v4-fast | 3.411 | 3.05 | 28.46 |
| 1 MB | neural-arith-v5-decode-fast | 3.374 | 3.07 | 48.27 |
| 1 MB | neural-arith-v5-accel | 3.517 | 0.98 | 45.60 |
| 1 MB | lzma6 | 3.683 | 1.52 | 42.90 |
| 1 MB | lzma1 | 3.108 | 9.20 | 38.58 |
| 1 MB | bz2 | 3.832 | 8.66 | 17.46 |
| 1 MB | zstd3-cli | 2.997 | 48.33 | 115.65 |

Decode vs lzma6, explicitly: v5 decode-fast reaches decode
parity class at 64 KB+ (docs 31.99 vs 32.13 MB/s at 64 KB,
43.13 vs 43.35 at 256 KB; SciFact 41.39 vs 41.04 at 256 KB,
48.27 vs 42.90 at 1 MB — superiority at 1 MB SciFact in this
run) with encode superiority at every size >=64 KB (e.g.
SciFact 1 MB 3.07 vs 1.52 MB/s), at ratio 8-11% below lzma6.
v4 decode is ~0.65-0.7x lzma6 (29.80 vs 43.35 docs 256 KB),
~4x v3 optimal decode. 8 KB: v5 ratio collapses (1.573 docs)
from uniform-snapshot bootstrap; v4/v3 are the 8 KB modes.

Triple-parity verdict (ratio >= lzma6 AND encode <= lzma6 AND
decode <= lzma6, same mode, single-thread): **not achieved by
any mode at any size/corpus**. Optimal (v3) passes ratio only
(SciFact all sizes, docs 64/256 KB); decode-fast (v5) passes
encode+decode at 256 KB/1 MB SciFact and near-parity decode on
docs, fails ratio; balanced (v4) and accel (v5) are intermediate
Pareto points. ARCHIVAL stays lzma; `neural_archival_gate`
evaluates all five modes per size. bz2 still beats every neural
mode on ratio+encode on SciFact (decode slower); zstd3 decode
is fastest at 1 MB with much lower ratio.

## v0.8.0 neural-arith v6 unified mode vs lzma6 (2026-12-26)

Single unified mode (format v6, default neural mode): v4 grammar +
matched-literal adaptive trees, accelerated optimal DP (hash6
tries 32, dominant-match finder skip 24, 17/16-bit hash tables,
cached offset prices), binary rANS entropy (8 interleaved
streams, 64 KiB segments) replacing the range coder. Native C
built -O3 -march=native on host (portable fallback in
scripts/build_native.py). Median of 5 + warmup, single-thread,
exact-verified, same harness. Corpora: repo docs corpus
(docs/*.md + README + CHANGELOG + mca_x/**/*.py + tests/*.py,
892,740 bytes at measurement; drifts as repo changes, 1 MB row
not padded) and BEIR SciFact text (7,783,563 bytes, fetched at
eval time, CC BY-NC, not committed). VM CPU throttled/shared;
ratios exact, speeds median.

| Corpus/size | unified r/enc/dec | lzma6 r/enc/dec | lzma1 | bz2-9 | zstd19 |
|---|---|---|---|---|---|
| docs 8 KB | 2.028 / 4.41 / 15.18 | 2.090 / 2.91 / 21.85 | 2.042/7.75/25.44 | 2.106/4.84/15.00 | 2.118/4.10/323.82 |
| docs 64 KB | 2.770 / 3.13 / 19.94 | 2.804 / 2.79 / 27.23 | 2.655/9.23/27.39 | 2.870/8.17/17.55 | 2.699/2.46/597.82 |
| docs 256 KB | 3.553 / 2.30 / 27.02 | 3.618 / 2.49 / 37.14 | 3.312/10.92/35.03 | 3.639/8.86/19.74 | 3.517/2.30/682.56 |
| SciFact 8 KB | 2.381 / 4.18 / 19.74 | 2.453 / 2.80 / 32.87 | 2.365/8.90/30.27 | 2.500/4.86/17.53 | 2.508/3.82/328.45 |
| SciFact 64 KB | 2.944 / 2.73 / 22.23 | 2.970 / 2.71 / 30.94 | 2.768/9.51/29.04 | 3.096/7.78/18.23 | 2.928/2.10/570.96 |
| SciFact 256 KB | 3.258 / 1.84 / 25.88 | 3.295 / 2.24 / 35.19 | 2.949/9.62/30.92 | 3.482/8.43/17.96 | 3.238/2.20/670.69 |
| SciFact 1 MB | 3.605 / 1.12 / 29.77 | 3.687 / 1.68 / 41.53 | 3.111/8.45/32.62 | 3.837/7.84/15.64 | 3.625/1.95/715.89 |

Triple-parity verdict (ratio AND encode AND decode >= lzma6):
**NOT passed at any size/corpus.** Exact gaps at >=64 KB: ratio
-0.9% to -2.2% below lzma6; encode at/above lzma6 at docs/SciFact
64 KB (+12%/+1%), below at 256 KB+ (-8% docs, -18%/-33% SciFact);
decode -27% to -28% below lzma6 (improved from v4 range-coder
decode, still the binding constraint: ~45k tokens/256 KB, match
token bits dominate; per-bit adaptive model replay is serial).
Unified ratio beats zstd19 at 64 KB+ on both corpora; bz2-9
ratio beats everything here (BWT) at far slower decode.
ARCHIVAL stays lzma; unified is default neural mode,
explicit-request only. Ablations/rejected mechanisms:
docs/NEURAL_CODEC_RESEARCH.md v0.8.0.

## v0.9.0 neural-arith v7 vs lzma6 basement (2026-12-26, dev VM)

lzma preset 6 is the basement benchmark (Stephen directive), not
the target. Parity gate: ratio/encode/decode all >= lzma6.
Superiority gate: ratio >= lzma6+3%, encode >= 1.5x lzma6 MB/s,
decode >= 1.25x lzma6 MB/s; ARCHIVAL promotion requires
superiority broadly. Ceiling codecs lzma9|EXTREME, bz2-9 and
zstd-19 (CLI; small-size decode includes subprocess overhead)
are shown so soaring past the basement is contextualized.
Median-5 + warmup, single-thread, exact-verified, same harness
(`python3 -m mca_x.mxmf.benchmark --codec-parity`; SciFact via
`MCA_X_BENCH_CORPUS`). Native mxna-5.0, peak RSS
129.8 MB docs / 145.4 MB SciFact.

Docs corpus (repo docs+code+tests distinct, 946199 B;
1 MB row skipped, not padded):

| Size | Codec | Ratio | Enc MB/s | Dec MB/s |
|---|---|---:|---:|---:|
| 8 KB | neural-arith-v7-unified | 2.074 | 7.2 | 37.09 |
| 8 KB | neural-arith-v7-bwt | 2.074 | 7.36 | 41.08 |
| 8 KB | neural-arith-v7-lz | 1.82 | 3.2 | 24.18 |
| 8 KB | neural-arith-v6-unified | 2.028 | 3.97 | 16.53 |
| 8 KB | lzma6 | 2.09 | 3.25 | 27.18 |
| 8 KB | lzma1 | 2.042 | 8.44 | 26.64 |
| 8 KB | lzma9e | 2.083 | 0.16 | 22.89 |
| 8 KB | bz2-9 | 2.106 | 4.73 | 15.88 |
| 8 KB | zstd19-cli | 2.116 | 0.11 | 3.39 |
| 64 KB | neural-arith-v7-unified | 2.803 | 7.31 | 30.92 |
| 64 KB | neural-arith-v7-bwt | 2.803 | 7.78 | 31.84 |
| 64 KB | neural-arith-v7-lz | 2.61 | 1.76 | 24.78 |
| 64 KB | neural-arith-v6-unified | 2.76 | 3.1 | 17.89 |
| 64 KB | lzma6 | 2.8 | 2.81 | 28.57 |
| 64 KB | lzma1 | 2.647 | 9.45 | 28.03 |
| 64 KB | lzma9e | 2.796 | 0.87 | 28.37 |
| 64 KB | bz2-9 | 2.856 | 8.32 | 18.54 |
| 64 KB | zstd19-cli | 2.689 | 0.61 | 23.5 |
| 256 KB | neural-arith-v7-unified | 3.54 | 8.16 | 32.84 |
| 256 KB | neural-arith-v7-bwt | 3.54 | 8.15 | 32.92 |
| 256 KB | neural-arith-v7-lz | 3.363 | 1.33 | 36.03 |
| 256 KB | neural-arith-v6-unified | 3.518 | 2.17 | 27.0 |
| 256 KB | lzma6 | 3.586 | 2.49 | 38.61 |
| 256 KB | lzma1 | 3.283 | 11.07 | 36.34 |
| 256 KB | lzma9e | 3.583 | 1.58 | 37.75 |
| 256 KB | bz2-9 | 3.602 | 9.27 | 20.43 |
| 256 KB | zstd19-cli | 3.48 | 1.29 | 23.92 |
| 1024 KB | skipped (corpus 946199 B) | | | |

SciFact text (7783563 B, fetched at eval time):

| Size | Codec | Ratio | Enc MB/s | Dec MB/s |
|---|---|---:|---:|---:|
| 8 KB | neural-arith-v7-unified | 2.434 | 7.92 | 41.51 |
| 8 KB | neural-arith-v7-bwt | 2.434 | 8.28 | 51.55 |
| 8 KB | neural-arith-v7-lz | 2.136 | 2.59 | 32.65 |
| 8 KB | neural-arith-v6-unified | 2.381 | 4.27 | 18.97 |
| 8 KB | lzma6 | 2.453 | 2.86 | 35.25 |
| 8 KB | lzma1 | 2.365 | 9.22 | 33.74 |
| 8 KB | lzma9e | 2.45 | 0.14 | 35.19 |
| 8 KB | bz2-9 | 2.5 | 5.09 | 17.93 |
| 8 KB | zstd19-cli | 2.508 | 0.12 | 3.81 |
| 64 KB | neural-arith-v7-unified | 3.045 | 7.95 | 32.24 |
| 64 KB | neural-arith-v7-bwt | 3.045 | 8.03 | 32.64 |
| 64 KB | neural-arith-v7-lz | 2.807 | 1.46 | 30.72 |
| 64 KB | neural-arith-v6-unified | 2.944 | 2.85 | 23.2 |
| 64 KB | lzma6 | 2.97 | 2.7 | 31.5 |
| 64 KB | lzma1 | 2.768 | 9.86 | 30.44 |
| 64 KB | lzma9e | 2.963 | 0.89 | 29.57 |
| 64 KB | bz2-9 | 3.096 | 8.22 | 19.52 |
| 64 KB | zstd19-cli | 2.928 | 0.61 | 23.11 |
| 256 KB | neural-arith-v7-unified | 3.426 | 7.72 | 32.3 |
| 256 KB | neural-arith-v7-bwt | 3.426 | 7.88 | 31.99 |
| 256 KB | neural-arith-v7-lz | 3.147 | 0.97 | 36.23 |
| 256 KB | neural-arith-v6-unified | 3.258 | 1.85 | 26.55 |
| 256 KB | lzma6 | 3.295 | 2.24 | 37.17 |
| 256 KB | lzma1 | 2.949 | 9.4 | 33.76 |
| 256 KB | lzma9e | 3.29 | 1.52 | 35.65 |
| 256 KB | bz2-9 | 3.482 | 8.43 | 18.75 |
| 256 KB | zstd19-cli | 3.238 | 1.24 | 78.03 |
| 1 MB | neural-arith-v7-unified | 3.922 | 7.41 | 33.2 |
| 1 MB | neural-arith-v7-bwt | 3.922 | 7.35 | 33.8 |
| 1 MB | neural-arith-v7-lz | 3.503 | 0.77 | 44.11 |
| 1 MB | neural-arith-v6-unified | 3.605 | 1.17 | 30.65 |
| 1 MB | lzma6 | 3.687 | 1.67 | 41.25 |
| 1 MB | lzma1 | 3.111 | 9.18 | 35.72 |
| 1 MB | lzma9e | 3.684 | 1.68 | 42.14 |
| 1 MB | bz2-9 | 3.837 | 8.39 | 16.97 |
| 1 MB | zstd19-cli | 3.625 | 1.79 | 196.14 |

Unified v7 margins vs lzma6 basement:

| Corpus/size | Ratio margin | Encode | Decode | Parity | Superiority |
|---|---:|---:|---:|---|---|
| docs 8 KB | -0.8% | 2.21x | 1.36x | no | no |
| docs 64 KB | +0.1% | 2.60x | 1.08x | **yes** | no |
| docs 256 KB | -1.3% | 3.28x | 0.85x | no | no |
| SciFact 8 KB | -0.8% | 2.79x | 1.15x | no | no |
| SciFact 64 KB | +2.5% | 2.95x | 1.03x | **yes** | no |
| SciFact 256 KB | +4.0% | 3.45x | 0.87x | no | no |
| SciFact 1 MB | +6.4% | 4.44x | 0.81x | no | no |

Verdict: encode soars past the basement everywhere (stretch
2x+ met); SciFact ratio soars at 256 KB/1 MB (+3% met, beats
bz2-9 ratio at 1 MB with ~2x bz2 decode) and nearly at 64 KB;
docs ratio is parity-class only (bz2-9/lzma9e still ahead);
decode is parity-class at 64 KB and below lzma6 at larger
sizes (lzma decode scales up with size; BWT symbol decode is
the binding constraint). Parity gate passes at 64 KB on both
corpora — first single mode to do so — superiority gate does
not pass broadly, so ARCHIVAL stays lzma and neural-arith
remains explicit-request only. No soaring claim beyond the
measured rows above.

## v0.10.0 neural-arith v8 vs lzma6 basement (2026-12-26, dev VM)

Unified v8: two-pass clustered-CDF BWT (W128, K=1/4/8 stored
prototype tables, 3-bit selectors) + screened LZP+BWT path +
SA-candidate LZ path, actual-size choice. Median-of-5 with
warmup, exact-verified, single-thread, native mxna-6.0.
Docs corpus: distinct repo docs+code+tests, 1,016,004 bytes at
measurement (1 MB row skipped, not padded). SciFact corpus:
7,783,563 bytes fetched at eval time. zstd via CLI (process
timing caveat at small sizes). Reproduce:
`python3 -m mca_x.mxmf.benchmark --codec-parity` and with
`MCA_X_BENCH_CORPUS=/tmp/scifact.txt`.

| Corpus/size | Codec | Ratio | Enc MB/s | Dec MB/s |
|---|---|---:|---:|---:|
| docs 8 KB | neural-arith-v8-unified | 2.041 | 5.55 | 66.01 |
| docs 8 KB | neural-arith-v7-unified | 2.074 | 7.20 | 39.44 |
| docs 8 KB | lzma6 | 2.090 | 3.07 | 25.86 |
| docs 8 KB | lzma9e | 2.083 | 0.15 | 26.37 |
| docs 8 KB | bz2-9 | 2.106 | 5.13 | 14.91 |
| docs 8 KB | zstd19-cli | 2.116 | 0.10 | 3.19 |
| docs 64 KB | neural-arith-v8-unified | 2.851 | 6.46 | 43.91 |
| docs 64 KB | neural-arith-v8-bwt | 2.851 | 8.82 | 44.66 |
| docs 64 KB | neural-arith-v8-lzp-bwt | 2.842 | 7.59 | 38.12 |
| docs 64 KB | neural-arith-v7-unified | 2.845 | 7.93 | 32.82 |
| docs 64 KB | lzma6 | 2.843 | 2.76 | 21.83 |
| docs 64 KB | lzma9e | 2.842 | 0.88 | 28.63 |
| docs 64 KB | bz2-9 | 2.902 | 8.53 | 18.90 |
| docs 64 KB | zstd19-cli | 2.738 | 0.63 | 27.62 |
| docs 256 KB | neural-arith-v8-unified | 3.433 | 6.34 | 44.18 |
| docs 256 KB | neural-arith-v8-bwt | 3.433 | 8.52 | 44.91 |
| docs 256 KB | neural-arith-v8-lzp-bwt | 3.422 | 7.49 | 39.47 |
| docs 256 KB | neural-arith-v7-unified | 3.380 | 7.64 | 30.56 |
| docs 256 KB | lzma6 | 3.412 | 2.56 | 36.84 |
| docs 256 KB | lzma9e | 3.412 | 1.66 | 35.79 |
| docs 256 KB | bz2-9 | 3.441 | 9.09 | 19.56 |
| docs 256 KB | zstd19-cli | 3.307 | 1.40 | 68.05 |
| SciFact 8 KB | neural-arith-v8-unified | 2.404 | 6.79 | 72.88 |
| SciFact 8 KB | neural-arith-v7-unified | 2.434 | 8.05 | 47.00 |
| SciFact 8 KB | lzma6 | 2.453 | 2.68 | 32.34 |
| SciFact 8 KB | lzma9e | 2.450 | 0.16 | 33.61 |
| SciFact 8 KB | bz2-9 | 2.500 | 5.12 | 17.12 |
| SciFact 8 KB | zstd19-cli | 2.508 | 0.11 | 3.45 |
| SciFact 64 KB | neural-arith-v8-unified | 3.054 | 6.37 | 45.78 |
| SciFact 64 KB | neural-arith-v8-bwt | 3.054 | 8.39 | 44.91 |
| SciFact 64 KB | neural-arith-v8-lzp-bwt | 3.045 | 7.16 | 39.38 |
| SciFact 64 KB | neural-arith-v7-unified | 3.045 | 7.59 | 32.55 |
| SciFact 64 KB | lzma6 | 2.970 | 2.67 | 32.20 |
| SciFact 64 KB | lzma9e | 2.963 | 0.91 | 30.59 |
| SciFact 64 KB | bz2-9 | 3.096 | 8.07 | 19.59 |
| SciFact 64 KB | zstd19-cli | 2.928 | 0.60 | 9.35 |
| SciFact 256 KB | neural-arith-v8-unified | 3.461 | 5.83 | 45.02 |
| SciFact 256 KB | neural-arith-v8-bwt | 3.461 | 7.24 | 44.78 |
| SciFact 256 KB | neural-arith-v8-lzp-bwt | 3.448 | 6.99 | 37.10 |
| SciFact 256 KB | neural-arith-v7-unified | 3.426 | 7.75 | 32.93 |
| SciFact 256 KB | lzma6 | 3.295 | 2.26 | 35.84 |
| SciFact 256 KB | lzma9e | 3.290 | 1.59 | 36.09 |
| SciFact 256 KB | bz2-9 | 3.482 | 8.80 | 18.64 |
| SciFact 256 KB | zstd19-cli | 3.238 | 1.32 | 77.24 |
| SciFact 1 MB | neural-arith-v8-unified | 3.976 | 5.90 | 44.26 |
| SciFact 1 MB | neural-arith-v8-bwt | 3.976 | 8.22 | 45.15 |
| SciFact 1 MB | neural-arith-v8-lzp-bwt | 3.961 | 7.07 | 39.83 |
| SciFact 1 MB | neural-arith-v7-unified | 3.922 | 7.53 | 31.53 |
| SciFact 1 MB | lzma6 | 3.687 | 1.88 | 43.46 |
| SciFact 1 MB | lzma9e | 3.684 | 1.73 | 42.11 |
| SciFact 1 MB | bz2-9 | 3.837 | 8.25 | 17.27 |
| SciFact 1 MB | zstd19-cli | 3.625 | 1.86 | 191.76 |

Unified v8 margins vs lzma6 basement:

| Corpus/size | Ratio margin | Encode | Decode | Parity | Superiority |
|---|---:|---:|---:|---|---|
| docs 8 KB | -2.3% | 1.80x | 2.67x | no | no |
| docs 64 KB | +0.3% | 2.34x | 2.01x | **yes** | no |
| docs 256 KB | +0.6% | 2.48x | 1.20x | **yes** | no |
| SciFact 8 KB | -2.0% | 2.52x | 2.27x | no | no |
| SciFact 64 KB | +2.8% | 2.39x | 1.42x | **yes** | no |
| SciFact 256 KB | +5.0% | 2.58x | 1.26x | **yes** | **yes** |
| SciFact 1 MB | +7.8% | 3.14x | 1.02x | **yes** | no |

Decode MB/s has run-to-run variance (lzma6 docs64 decode
21.8-29.0 MB/s across runs this round; v8 decode stable
41-46 MB/s at >=64 KB). Verdict: encode superiority floor
passed everywhere (3x class at SciFact 1 MB); SciFact ratio
soars at 256 KB/1 MB and nearly at 64 KB, beating bz2-9
ratio at 1 MB with 2.6x bz2 decode; docs ratio parity-plus
only (bz2-9 still ahead docs); decode superiority passed at
64 KB both corpora and SciFact 256 KB this run, missed at
docs 256 KB (1.20x) and SciFact 1 MB (1.02x). Parity gate
passes >=64 KB both corpora; superiority gate passes at
SciFact 256 KB but NOT broadly — ARCHIVAL stays lzma,
version 0.10.0 not 1.0.0. LZP ablation: ratio-neutral on
text at all parameters, kept screened for repetitive data
(64 KB repeated docs: lzp+ctx-bwt 3974 B payload vs ctx-bwt
5687 B). Autopoietic viability + honest 3x bounds:
docs/AUTOPOIETIC_CODEC.md.

## v0.11.0 neural-arith v9 vs lzma6 basement (2026-12-26, dev VM)

Unified v9: fused-token (zero-run class x MTF literal class,
alphabet 308, extra-bits side stream) clustered-CDF BWT —
~0.39 tokens/byte vs v8 ~0.60 symbols/byte — factorized
run/literal prototype tables (K=4/8/12, windows 128/64),
inheritance of cluster-prototype genes across segments with
mutation (boosted K) and selection by measured bits vs cold,
screened LZP/LZ paths, dictionary-primed LZ path (immune
dictionary, below). Median-of-5 with warmup, exact-verified,
single-thread, native mxna-7.0. Docs corpus 1,098,406 bytes
(repo grew; 1 MB row now runs and hits the screened LZ DP on
highly repetitive concatenated code — encode collapses for
both v8/v9 unified there, bwt mode unaffected). SciFact
7,783,563 bytes. zstd via CLI (process timing caveat).

| Corpus/size | Codec | Ratio | Enc MB/s | Dec MB/s |
|---|---|---:|---:|---:|
| docs 8 KB | neural-arith-v9-unified | 2.005 | 3.89 | 44.25 |
| docs 8 KB | neural-arith-v8-unified | 2.041 | 6.40 | 55.26 |
| docs 8 KB | lzma6 | 2.090 | 2.50 | 42.43 |
| docs 64 KB | neural-arith-v9-unified | 2.838 | 5.74 | 35.07 |
| docs 64 KB | neural-arith-v9-bwt | 2.838 | 7.79 | 37.71 |
| docs 64 KB | neural-arith-v8-unified | 2.851 | 5.98 | 40.72 |
| docs 64 KB | lzma6 | 2.843 | 2.45 | 32.53 |
| docs 64 KB | bz2-9 | 2.902 | 8.96 | 17.45 |
| docs 256 KB | neural-arith-v9-unified | 3.440 | 5.79 | 36.97 |
| docs 256 KB | neural-arith-v9-bwt | 3.440 | 7.74 | 42.64 |
| docs 256 KB | neural-arith-v8-unified | 3.462 | 5.72 | 44.23 |
| docs 256 KB | lzma6 | 3.443 | 2.18 | 41.03 |
| docs 256 KB | bz2-9 | 3.470 | 9.33 | 19.87 |
| docs 1 MB | neural-arith-v9-unified | 5.046 | 0.86 | 48.22 |
| docs 1 MB | neural-arith-v9-bwt | 5.025 | 8.10 | 49.46 |
| docs 1 MB | lzma6 | 5.121 | 2.07 | 61.36 |
| SciFact 8 KB | neural-arith-v9-unified | 2.350 | 5.37 | 42.52 |
| SciFact 8 KB | lzma6 | 2.453 | 2.37 | 26.72 |
| SciFact 64 KB | neural-arith-v9-unified | 3.043 | 4.73 | 31.78 |
| SciFact 64 KB | neural-arith-v8-unified | 3.054 | 6.03 | 44.29 |
| SciFact 64 KB | lzma6 | 2.970 | 2.49 | 29.83 |
| SciFact 256 KB | neural-arith-v9-unified | 3.447 | 5.55 | 43.38 |
| SciFact 256 KB | neural-arith-v8-unified | 3.461 | 5.57 | 44.92 |
| SciFact 256 KB | lzma6 | 3.295 | 2.03 | 39.85 |
| SciFact 256 KB | bz2-9 | 3.482 | 9.04 | 18.74 |
| SciFact 1 MB | neural-arith-v9-unified | 3.951 | 5.01 | 43.87 |
| SciFact 1 MB | neural-arith-v8-unified | 3.976 | 4.68 | 44.52 |
| SciFact 1 MB | lzma6 | 3.687 | 1.50 | 46.89 |
| SciFact 1 MB | bz2-9 | 3.837 | 7.82 | 16.61 |

Unified v9 margins vs lzma6 basement (ratio / encode / decode):
docs 64 KB -0.2% / 2.34x / 1.08x; docs 256 KB -0.1% / 2.66x /
0.90x; SciFact 64 KB +2.5% / 1.90x / 1.07x (parity yes);
SciFact 256 KB +4.6% / 2.73x / 1.09x (parity yes); SciFact
1 MB +7.2% / 3.33x / 0.94x. **Superiority gate (ratio +3%,
encode 1.5x, decode 1.25x) passes nowhere this round** —
decode 1.25x is the binding miss, docs ratio second.
ARCHIVAL stays lzma; version 0.11.0, not 1.0.0. Fused-token
ratio loss vs v8 is 0.4-0.6% (target <0.3% missed); decode is
v8-class in isolated ablation (docs256 42.0 vs 42.0 MB/s,
SciFact1M 43.8 vs 42.7) but not 55 MB/s class — the serial
inverse-MTF expansion + LF walk, not symbol count, is now the
bottleneck.

Ablations (4x256 KB blocks): inheritance-only (2 iters,
boosted K) encode +2-7% vs cold-12 at +0.05% bytes;
selection-by-bits recovers cold ratio exactly at encode cost;
cold-2-iters +0.23-0.26% bytes. Prev-literal-class contexts
and LZP dictionary priming measured and dropped.

Immune-memory dictionary (fabric): train on 10 repo docs
(52,951-byte dictionary, 196 antibodies: representative
excerpts + recurring substrings), held-out 6 related docs:
stored bytes 23,502 plain -> 19,808 primed (**-15.7%**);
dictionary storage amortizes after ~72 such objects.
Single-object path keeps smaller actual payload (no
regression). Primed encode is slower (plain+primed both
tried; dictionary-history SA) — measured, documented.

## v0.12.0 architecture ranking + deployment defaults (2026-12-26)

Ranking vs basement lzma6 and ceiling codecs, from the measured
tables above (median-of-5, exact-verified, single-thread):

| Rank | Architecture | Ratio vs lzma6 | Encode | Decode | Verdict |
|---|---|---|---|---|---|
| 1 (default) | neural-arith v9 unified + immune dictionary (fabric) | SciFact +2.5/+4.6/+7.2%, docs ~0%; dictionary -15.7% stored on held-out related docs | 1.9-3.3x | 0.90-1.09x | BALANCED/DENSITY bytes default; T3 cold tier |
| 2 | bz2-9 | docs ratio crown (2.902/3.470), SciFact beaten at 1 MB | ~3-4x | ~0.45x | ratio reference, decode too slow for default |
| 3 | zstd19 | ratio below v9 >=64 KB both corpora | ~1x class | fastest (CLI caveat) | decode reference |
| 4 | lzma9e | ~= lzma6 ratio here | slowest | ~lzma6 | T4 deep archive |
| basement | lzma6 | — | — | — | ARCHIVAL default until superiority gate (ratio+3%/enc1.5x/dec1.25x) passes broadly |

Profile defaults in code (`codecs.PROFILES`, tested): BALANCED and
DENSITY bytes = neural-arith unified (native required, honest
zlib/lzma fallback recorded), immune dictionary enabled in fabric
profiles (actual-size choice, no single-object regression);
RESPONSIVENESS identity; LOW-POWER-EDGE zlib deferred; ARCHIVAL
lzma with neural-arith as named candidate.

Defect fix (screening cost bound): docs-1 MB repetitive unified
encode 0.81 -> 4.82 MB/s (parent corpus construction, median-of-3)
at ratio 4.941 -> 4.918 (-0.5%); LZ DP trial now requires sampled
mean match in (24,256] AND best-so-far ratio <4, LZP trial screen
tightened 0.90 -> 0.80 transformed size. Repetitive class still
selects LZP (390 B vs bwt 463 B on 128 KiB repeated text).
Regression test: tests/test_deployment_prep.py.

Load/startup (dev VM, SQLite seeded, rate limit raised):
import mca_x.server 0.29 s; 16 clients x 25 reasoning queries =
400 requests, 0 errors, p50 115 ms, p95 196 ms, ~105 req/s,
RSS ~35 MB, graceful SIGTERM exit 0, structured JSON logs.
Default rate limit 240/min/IP returns 429 by design (161/400 in
the unraised run). Backup/restore drill: SQLite backup + restore
verified incl. mxmf_dictionaries (1) / entries (118) / objects (6)
after dictionary training. Docker build/run proof boundary: no
Docker in dev VM; image/compose/APK proofs run in CI after
Stephen pastes the final workflow.

## v0.13.0 — decode-wall round (decoder-only, format unchanged)

Profile first (instrumented native ft9_decode, docs 256 KB,
~5.5 ms total): setup/alias 0.14 ms, rANS symbols 1.36 ms (25%),
fused expansion/inverse-MTF 2.03 ms (37%), LF build 0.66 ms
(12%), LF walk 1.34 ms (24%). SciFact 1 MB similar shares.

Shipped (all decoder-only; encoded bytes and ratio identical):
32-bit packed rANS alias (neutral alone), uint8 L array when
alphabet <=256 + memset zero-runs (+3-6% decode), 2-step then
4-step LF jump pointers (walk loads once per 4 output bytes;
largest single win), block-fused rANS+expansion per window.
Dropped by measurement: jump-build prefetch (hurt/noise).

Measured (min-of-15 decode, this VM, unified vs lzma6):
docs 64 KB dec 49.1 vs 30.2 MB/s (1.63x), 256 KB 52.3 vs 37.1
(1.41x), 1 MB 63.2 vs 56.0 (1.13x); SciFact 64 KB 52.6 vs 33.1
(1.59x), 256 KB 53.8 vs 37.5 (1.43x), 1 MB 53.5 vs 43.1
(1.24x). Decode target >=1.25x met at 256 KB both corpora,
near at SciFact 1 MB; 8 KB still below (fixed overhead, lzma
decode fastest at small sizes). Encode unchanged 2.1-3.3x.
Ratio unchanged: docs ~0%, SciFact +2.6/+4.6/+7.2%.
Superiority gate still not broad (docs ratio), ARCHIVAL stays
lzma, version 0.13.0 not 1.0.0.

CI fix (separate): zero-dependency test job failure root cause
was numpy absence, not Python 3.11 — pure-Python KVTC power
iteration returned eigenvalues unsorted (numpy eigh path sorted).
Reproduced with Python 3.11.18, CI=true, no native, no numpy:
1 failure (test_pca_and_bit_allocation_invariants). Fixed:
sign-insensitive power-iteration convergence + explicit
descending sort of eigenpairs in pca_basis zero-dep path.

## v0.14.0 — entropy-minimized ctx-BWT v10 + cyclic logic (2026-12-26)

Honest frame: source entropy cannot be eliminated. Lossless
coding is lower-bounded by conditional entropy; the goal is
minimizing redundancy = achieved bits/byte minus measured
conditional-entropy estimates. "Cyclic logic" is the feedback
architecture (inheritance genes, immune dictionary,
consolidation, adaptive correction) where each cycle's output
model primes the next cycle, converging toward that bound.

Diagnosis: docs corpus (code+markdown+tests mix). Per-type:
markdown v9 already beats lzma6; Python/tests trail slightly.
v9 fused tokens lose 0.4-0.6% ratio vs v8 ctx symbols. v8
clustered-CDF ideal payload already beats bz2 payload, but the
raw stored header (6-bit quanta tables + selectors; ~470 B at
docs 64 KB, ~1,218 B at 256 KB) ate the win. Quanta-sequence
conditional entropy is far below raw size: the header was the
redundancy. Mechanisms A/B'd and dropped by measurement:
order-1/2 secondary contexts over BWT symbols (hurt), prev-
adaptive mixture (+~5-25 B ideal, not worth decode cost),
substring substitution (destroys BWT context, hurt), finer
segment path choice (context loss, hurt), naive PPM (adaptation
lag, much worse), quanta capping (payload loss > header gain),
selector switch-penalty Viterbi (hurt), base+delta table sharing
(worse than two-pass), 4-step LF jump pointers on ctx path
(build cost dominates; packed walk faster: 13.4 -> 7.5 ms).

Shipped v10: ctx-BWT symbols (v8 symbolization), tuned cluster
schedule (K12/W64 >=98K syms, K6/W96 mid, K4/W128 small),
entropy-coded header (quanta context-freq tables stored as
quanta under adaptive exact-prev rANS, quanta under those
tables with prev_q>>4 contexts, selectors adaptive exact-prev;
header 356 B docs 64 KB / 1,215 B docs 256 KB), 8 checkpoint
chains, packed LF walk, uint8 rANS alias, screened
LZP/LZ/dictionary paths by actual size. Native C + bit-exact
Python reference; legacy v1-v9 decode preserved.

Measured (median-of-7, this VM, single-thread; corpus grew
slightly with the new module):

| corpus/size | v10 B | lzma6 | lzma9e | bz2-9 | zstd19 | ratio vs lzma6 | enc | dec |
|---|---|---|---|---|---|---|---|---|
| docs 8 KB | 4,093 | 3,920 | 3,932 | 3,889 | 3,872 | -4.23% | 1.47x | 1.11x |
| docs 64 KB | 22,806 | 23,168 | 23,212 | 22,703 | 24,051 | +1.59% | 2.05x | 1.04x |
| docs 256 KB | 74,796 | 76,556 | 76,676 | 75,225 | 79,345 | +2.35% | 2.23x | 0.92x |
| docs 1 MB | 209,214 | 208,196 | 208,104 | 215,747 | 213,560 | -0.49% | 2.53x | 0.70x |
| SciFact 8 KB | 3,475 | 3,340 | 3,344 | 3,277 | 3,266 | -3.88% | 2.48x | 1.09x |
| SciFact 64 KB | 21,285 | 22,064 | 22,116 | 21,170 | 22,382 | +3.66% | 2.10x | 1.01x |
| SciFact 256 KB | 75,026 | 79,552 | 79,676 | 75,287 | 80,968 | +6.03% | 2.03x | 0.85x |
| SciFact 1 MB | 261,680 | 284,380 | 284,628 | 273,298 | 289,227 | +8.67% | 2.80x | 0.76x |

Decode note: this round's median decode multiples are below
v0.13.0's min-of-15 report (shared-CPU VM variance; lzma decode
is fast at larger sizes). ctx symbols are ~1.5x fused-token
count, so v10 decode trails v9's best-case while winning ratio.

Entropy/redundancy (plug-in order-k bpb; order-3 is optimistic,
model cost excluded):

| corpus/size | H0 | H1 | H2 | H3 | v9 | v10 | lzma6 | bz2 |
|---|---|---|---|---|---|---|---|---|
| docs 64 KB | 5.153 | 3.774 | 2.563 | 1.524 | 2.832 | 2.784 | 2.828 | 2.771 |
| docs 256 KB | 5.189 | 3.969 | 2.756 | 1.738 | 2.323 | 2.283 | 2.336 | 2.296 |
| docs 1 MB | 4.855 | 3.701 | 2.577 | 1.691 | 1.619 | 1.596 | 1.588 | 1.646 |
| SciFact 64 KB | 4.570 | 3.557 | 2.664 | 1.689 | 2.629 | 2.598 | 2.693 | 2.584 |
| SciFact 256 KB | 4.617 | 3.624 | 2.805 | 1.936 | 2.321 | 2.290 | 2.428 | 2.298 |
| SciFact 1 MB | 4.642 | 3.654 | 2.874 | 2.046 | 2.025 | 1.996 | 2.170 | 2.085 |

Redundancy gap vs H2 shrank (docs 64 KB: v9 +0.269 -> v10
+0.221 bpb; docs 256 KB: -0.433 -> -0.473, i.e. below order-2
plug-in thanks to BWT context). Gap vs optimistic H3 remains
~0.55-1.26 bpb; that is model-cost + adaptation reality, not
eliminable entropy.

Cyclic convergence (sequential 64 KB docs chunks; dictionary =
prior chunks capped 128 KB; cumulative stored bytes):
cycle 0 cold 22,806; cumulative saving vs cold: cycle1 3.0%,
cycle2 7.1%, cycle3 9.3%, cycle4 9.2%, cycle5 9.6%, cycle6
9.1%, cycle7 8.7%. Converges ~-9% cumulative. Deterministic,
tenant-isolated via fabric dictionary versioning, canonical
originals never mutated. Cyclic/fabric superiority is reported
separately from cold single-object superiority.

Superiority verdict: ratio >=+3% cold at SciFact 64 KB+ only;
docs +1.59/+2.35% (blocker narrowed, not cleared); encode
>=1.5x everywhere >=64 KB; decode >=1.25x nowhere in this
round's medians. Gate not broad; ARCHIVAL stays lzma; v0.14.0
not 1.0.0.

## v0.15.0 — fused-ctx BWT v11 decode lever + peak preservation (2026-12-26)

Profile first (instrumented v10 ctx decode, 256 KB, both corpora):
inverse-MTF expansion ~38%, rANS symbols ~34%, LF walk ~14%,
LF build ~10%, header decode ~4%, alias/setup ~2%.

Mechanisms kept (ablation, interleaved same-process A/B):
- Native ctx decoder in place (format unchanged): fused
  per-window rANS+expansion, packed freq/cum, 32-byte SIMD MTF
  head, uint8 L + memset runs: ctx decode 35-37 -> 44-47 MB/s
  at 256 KB. Legacy decoder retained for full-alphabet segments.
- Fused tokens with finer classes (run exact <=15, literal
  exact <=31) + factorized clustered tables in entropy-coded
  header: token count 0.61 -> 0.39/byte.
- 14-bit rANS precision: at 12-bit, freq-floor waste over the
  836-token alphabet cost ~2.5% ratio vs ctx; at 14-bit fused
  bytes match ctx within 0.01-0.11% at 256 KB.
- Two-level alias (4096 coarse + adjust): +~4% decode at 256 KB.
- rc/lc lookup tables + prefetch-next LF walk: +2-4% decode.
Dropped by measurement: LF chains 4/16/32 (8 optimal, more =
prefetch/cache thrash), 16 rANS streams (slower +64 B), extra-bit
class tables (slower), 13-bit precision (ratio/decode worse).

Margins vs lzma6 basement (median-of-9, warmup, exact verified;
docs corpus = repo docs+code+tests distinct, SciFact title+text;
shared-CPU VM — decode medians vary run to run, ranges given
where repeated):

| corpus/size | v11 unified bytes | ratio vs lzma6 | encode | decode |
|---|---:|---:|---:|---:|
| docs 8 KB | 4,065 | -3.57% | 1.40x | 0.66x |
| docs 64 KB | 23,043 | +0.92% | 1.77-2.20x | 0.97-1.33x |
| docs 256 KB | 75,533 | +2.37% | 2.51-2.62x | 1.19-1.43x |
| docs 1 MB | 207,395 | -0.83% | 3.09-3.15x | 0.85-0.90x |
| SciFact 8 KB | 3,481 | -4.05% | 1.47-1.88x | 0.57-0.60x |
| SciFact 64 KB | 21,408 | +3.21% | 2.39x | 1.18-1.20x |
| SciFact 256 KB | 75,171 | +5.95% | 2.47-2.59x | 1.16-1.17x |
| SciFact 1 MB | 261,742 | +8.79% | 3.09-3.37x | 0.97-1.00x |

Ceiling context: bz2-9 ratio still ahead on docs 64 KB
(+2.12%) and SciFact 64 KB (+4.16%), beaten at SciFact
256 KB/1 MB; zstd19 ratio below v11 at >=64 KB, decode far
faster (600+ MB/s class); lzma9e ~= lzma6 ratio, slower encode.

Peak-vs-current (Stephen peak-preservation directive):
| metric | historical peak | v0.15.0 | status |
|---|---|---|---|
| decode @256 KB | 1.41-1.43x (v0.13, min-of-15) | medians 1.16-1.43x docs / 1.16-1.17x SciFact; interleaved min 52-54 MB/s (~1.3x) | around peak, VM-variance bound; fused + ctx-fast paths both preserved |
| encode | 2.0-3.3x | 2.4-3.4x unified (fused-only mode higher) | maintained |
| ratio docs 256 KB | +2.35% (v0.14) | +2.37% unified, ctx mode +2.38% | maintained |
| ratio SciFact 1 MB | +8.67% (v0.14) | +8.79% | exceeded |
| load | ~105 req/s p50 115 ms | 97.6 req/s p50 123 ms p95 248 ms, 0 errors (16x25) | within VM variance |
| startup/RSS | 0.29 s / 35 MB | import 0.19 s / RSS 22 MB | maintained |
| cyclic dictionary | ~-9.6% cumulative | unchanged fabric path, dictionary screen preserved | maintained |
| dictionary held-out | -15.7% stored bytes | unchanged dict path | maintained |

Superiority verdict: ratio >=+3% at SciFact >=64 KB only;
encode >=1.5x everywhere >=64 KB; decode >=1.25x at 256 KB in
some runs, not robustly on this shared-CPU VM. Gate not broad;
ARCHIVAL stays lzma; v0.15.0 not 1.0.0. Next levers: LF
build/walk redesign (jump pointers retuned), header renorm
interval, thread-parallel segment decode as reported bonus.
