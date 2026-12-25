# MCA-X Benchmarks — measured results

Reproduce: `python3 -m mca_x.benchmark` (add `--json` for machine output).
Baseline and MCA-X run on the **identical** seeded dataset (14 domains,
9 entities, 12 records, 3 hyperedges), identical 8 queries, identical
top-k/context budget. The baseline is naive keyword-only RAG over all
domains (no domain gating, no semantic score, no hypergraph expansion).
Relevance is judged by seeded record attributes (predicate labels).

## Measured run (2026-12-25, CPU, Python 3.12, 5 repeats/query)

| System | P@5 | R@5 | MRR | nDCG@5 | Evidence coverage | p50 | p95 |
|---|---|---|---|---|---|---|---|
| Naive RAG baseline | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 | 1.13 ms | 1.55 ms |
| MCA-X domain-gated hybrid | 0.325 | 1.000 | 1.000 | 1.000 | 1.000 | 1.25 ms | 2.24 ms |

Ablation latency (p50): gated without hypergraph expansion 1.04 ms;
gated full 1.22 ms.

Structural checks (capabilities the baseline does not have):
- Multi-hop traversal from `app_a`: 4 nodes via hyperedges.
- Causal path `dep_x → vuln_1`: found.
- Temporal filter `as_of=2026-02-01`: 1 result (validity-window respected).
- Cross-domain shared entity (software ↔ cybersecurity): `dep_x`.
- Contradiction detection probe: pass. Schema rejection probe: pass.
- Provenance completeness on seeded records: 1.000.

## Honest interpretation
On this **small synthetic dataset the two systems tie on retrieval
quality** — the dataset is too small and too clean to discriminate, and
MCA-X pays ~0.1–0.7 ms for gating/hypergraph work. No retrieval-quality
improvement is claimed. What the benchmark proves is mechanics:
domain gating, hybrid scoring, temporal filtering, hypergraph expansion,
contradiction/schema/provenance checks all execute correctly and cheaply.
The hypothesis that MCA-X beats conventional RAG on complex multi-domain,
long-horizon problems at equal context budget remains **untested** until a
larger, adversarial, real-world corpus with held-out queries is run —
that is the next benchmark milestone, and results will be reported
whichever way they land. Comparisons must keep model, source data, and
context budget identical, or report the differences explicitly.
