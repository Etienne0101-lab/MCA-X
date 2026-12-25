# MCA-X Benchmarks — measured results

Reproduce: `python3 -m mca_x.benchmark` (add `--json` for machine output).
Two suites ship: **v2** (the discriminating comparison) and **v1** (the
original 12-record seeded smoke, kept as a regression check).

## Benchmark v2 — MCA-X vs conventional RAG (v0.2.0)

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
