# Autopoietic codec — viability analysis (v0.10.0)

Stephen's commission: consider viability and brainstorm bleeding-edge
innovation based on biomimetic autopoiesis to engineer a dynamic
artificial-neural-network-style architecture from the existing
architecture, a nonlinear solution to physical bottlenecking, aiming
at ratio/encode/decode superiority of at least 3x on all fronts
vs the lzma6 basement. This document maps mechanisms to the existing
CaSPAC/v7/v8 components, gives an honest 3x analysis with measured
entropy bounds, and reports two measured prototypes. No bound is
faked: where 3x is impossible at segment scale, the proof is below
and the real ceiling/target is stated instead.

## Concepts and sources

- **Autopoiesis** (Maturana & Varela, *Autopoiesis and Cognition*,
  1980; Varela, Maturana & Uribe 1974): a system organized as a
  network of processes of production of components which
  (i) through their interactions continuously regenerate the network
  that produced them and (ii) constitute the system as a concrete
  unity by specifying its boundary. The cell membrane is produced
  by the metabolism it contains. https://en.wikipedia.org/wiki/Autopoiesis
- **Neural cellular automata / morphogenesis** (Mordvintsev et al.,
  *Growing Neural Cellular Automata*, Distill 2020): identical cells
  with a shared learned local update rule grow, persist, and repair a
  global pattern from local sensing only, no global state.
  https://arxiv.org/html/2205.01681
- **Context mixing / neural compression ceiling**: PAQ8px ~1.27
  bits/byte and CMIX ~1.17 bpb on enwik8 (100 MB) at 0.5-5 KB/s and
  16-64 GB RAM; both degrade sharply on small inputs (CMIX 1.63 bpb
  on the 152 KB alice29.txt) because the model ensemble needs large
  inputs to warm up. https://arxiv.org/html/2602.19626

## Mechanism mapping: biomimetic -> codec

Existing foundation (not replaced): CaSPAC causal snapshots and
adaptive correction (v0.7.0), SA-IS + BWT/MTF + snapshot CDF (v7),
two-pass clustered CDF tables + LZP path + screened actual-size path
choice (v8), checkpoint-parallel inverse BWT, integer deterministic
models with bit-exact Python reference.

| Biomimetic mechanism | Codec mapping (from existing components) | Expected metric effect | Implementation cost | Viability verdict |
|---|---|---|---|---|
| Cell as autopoietic unity | 1 MiB segment = cell; segment produces its own model (clustered CDF tables / snapshot) from its own symbols and stores it in its boundary (header) | Already realized in v8: stored tables remove decoder re-adaptation; decode +30-40% vs v7 measured | Done | **Viable, shipped (v8)** |
| Membrane / self-produced boundary | Causal snapshot (CaSPAC) and stored cluster tables + selectors: boundary specified by components the segment itself produced, not imposed globally | Ratio: local distribution drift captured without global model; decode: zero counting/rebuild | Done | **Viable, shipped (v7/v8)** |
| Metabolism / homeostasis | Adaptive correction (CaSPAC EMA prices, CDF correction rebuilds): internal state regulated toward prediction accuracy | Measured v0.7.0: correction 4096-symbol interval joint optimum; on top of v8 tables measured neutral, dropped | Done / dropped where neutral | **Viable where measured; neutral on v8 tables** |
| Reproduction / inheritance | Segment-to-segment model inheritance: cluster-table "genes" (prototype distributions) reproduced into the next segment as clustering initialization, mutated by re-clustering iterations, fitness = actual bits | Prototype measured below: 2 inherited iterations ≈ 12 cold iterations ratio (±0.11%), clustering time ~4x less; encode gain small (SA dominates), ratio neutral | Medium: encoder state across blocks, native API + reference mirror | **Viable, prototyped; integrate next round** |
| Evolution / genetic programming | Mutation/selection on stored table quanta (qt genes), fitness = exact total bits incl. table/selector cost | Prototype measured below: +0.06% ratio at 64 KB, large eval cost naive; incremental delta eval in C could make it cheap but gain ceiling tiny | Medium | **Not viable as ratio lever (measured); dropped** |
| Immune memory / antibody dictionary | Persistent dictionary of frequent strings/contexts retained across objects (MXMF fabric level), priming LZP/LZ candidate search; clonal selection = keep entries that saved bits, apoptosis = evict entries that stop paying | Ratio on repeated-structure corpora (memory fabric objects share schemas); zero effect on single cold segment; decode unaffected if dictionary is decoder-known | High: dictionary versioning, tenant isolation (no shared dictionaries across security boundaries — standing MXMF rule), storage accounting | **Viable at fabric level, not segment codec; future round** |
| STDP / synaptic plasticity | Context weights updated by timing/co-occurrence rules instead of count decay (PAQ mixer weights are the existing analogue) | Bit-model prototype measured ratio 2.0-2.5 alone, far below BWT path; plasticity variants of adaptive correction measured neutral | Medium | **Not viable as primary model (measured); mixer-weight niche only** |
| Apoptosis / context pruning | Prune contexts/clusters whose stored cost exceeds bits saved (K selection by nsyms in v8 is the coarse form; per-cluster merge test is the fine form) | Ratio: table overhead is the binding term at 8-64 KB; K=1/4/8 tuning measured -0.7 to -2.4% bytes | Low-medium | **Viable, partially shipped (adaptive K)** |
| Symbiosis | Path selection among ctx-bwt / lzp+bwt / lz by actual encoded size: cooperating specialists, membrane-local decision per segment | Already realized: repetitive data LZP path 4127 B vs ctx-bwt 5868 B vs lz 4674 B (64 KB repeated docs) | Done | **Viable, shipped (v7/v8)** |
| Morphogenesis / NCA local rules | Windows as cells with local selector state; cluster assignment is a local rule applied in parallel; no global distribution assumed | Already the v8 structure; NCA-style iterated local refinement = clustering iterations | Done in substance | **Viable, shipped in substance (v8)** |
| Stigmergy | Shared traces in the environment: SA/LCP structure and LZP hash table are pheromone-like traces later positions read; MXMF access tracking (ACMM) is fabric-level stigmergy | Encode: candidate search cost; already realized | Done | **Viable, shipped** |
| Self-repair | SHA-256 integrity + corruption refusal; checkpoint chains localize damage; fabric-level replica/derivative regeneration | Integrity, not ratio/speed; refusal tested incl. corrupt sweep | Done | **Viable, shipped** |
| Homeostatic resource regulation | ACMM tiering + deployment profiles regulate memory/compute; encode screening (mean-match, LZP transformed-size) regulates work per segment | Encode protected: screening is why unified encode soars | Done | **Viable, shipped** |

## Nonlinear bottleneck framing

Where linear scaling breaks:

1. **Per-symbol serial decode.** BWT path decode is ~0.6
   symbols/byte; each symbol step (rANS state update, MTF list move,
   LF walk step) is a serial dependency chain. Adding model
   sophistication (contexts, mixing) adds serial work per symbol —
   ratio gains are bought with decode collapse (CMIX: 1.17 bpb at
   0.5-5 KB/s). The dynamic architecture routes around it by moving
   model production to encode time (two-pass tables: the segment
   produces its own boundary), interleaving independent streams and
   LF chains (parallel cells), and SIMD front-16 MTF moves. Decode
   went 31-33 MB/s (v7) to 41-45 MB/s (v8) at 64 KB-1 MB measured.
2. **Candidate search encode.** Optimal parsing candidate search was
   profiled at ~72% of optimal encode time (v0.7.0). Screening
   (sampled mean match, LZP transformed size) is a membrane-local
   decision that skips work the segment does not need; unified
   encode stays 2.3-3.3x lzma6 instead of collapsing to DP speed.
3. **Model warm-up / re-adaptation.** Adaptive models pay ratio and
   time relearning each segment. Inheritance (prototype below)
   removes most re-adaptation: offspring segments start from parent
   genes. This is the nonlinear term: cost per segment falls as the
   population of segments grows, instead of scaling linearly with
   segment count at cold-start cost.
4. **Table overhead vs segment size.** Stored model cost is fixed
   per segment while gains scale with size; adaptive K (apoptosis)
   keeps the boundary cost proportional to what the cell can pay.

## Honest 3x analysis

Basement: lzma preset 6, single-thread, docs + SciFact,
64 KB/256 KB/1 MB (BENCHMARKS.md v0.10.0).

### Encode 3x — near/over, protect and extend
Measured v8 unified encode 2.3-3.3x lzma6; v8 bwt mode 2.8-4.6x.
3x encode is realistic at larger sizes and in bwt mode; unified
pays LZP screening + LCP construction. Levers: cheaper screening
(sampled LZP), inheritance removing clustering iterations,
SA-IS constant-factor work. Verdict: **3x encode achievable
broadly with screening-cost work; not yet at 64 KB unified.**

### Decode 3x — architecture exists, ratio trade is the question
3x lzma6 decode = ~85-130 MB/s class at our sizes. zstd-19 decode
measured 78-185 MB/s (CLI) at ratio below v8 at >=64 KB, proving
decode headroom exists in LZ77-family designs with raw-offset
matches and wide literal copies. BWT-family decode is structurally
per-symbol (~0.6 sym/byte serial chains); reaching 100+ MB/s at
bz2-class ratio would require a different symbolization (fewer,
wider symbols: packed run/literal super-symbols, table-driven
multi-symbol decode) or an LZ path with BWT-class ratio, neither
measured yet. Current v8 decode 41-45 MB/s (1.0-1.6x lzma6).
Verdict: **3x decode not reachable by tuning the BWT path;
requires symbolization redesign. Named next research round.**

### Ratio 3x — impossible at segment scale, proof by measured entropy
3x lzma6 ratio means ratio 8.6-11.1, i.e. 0.72-0.93 bits/byte.
Measured plug-in conditional entropies (optimistic: ignores model
description cost, sparse-context bias downward):

| Corpus/size | lzma6 ratio | 3x target bpb | order-2 H bpb | order-3 H bpb (plug-in, optimistic) | best-known ratio cluster |
|---|---:|---:|---:|---:|---|
| docs 64 KB | 2.867 | 0.93 | 2.51 | 1.47 | bz2-9 2.925, v8 2.877 |
| docs 256 KB | 3.532 | 0.75 | 2.73 | 1.70 | bz2-9 3.554, v8 3.545 |
| SciFact 64 KB | 2.970 | 0.90 | 2.66 | 1.69 | bz2-9 3.096, v8 3.054 |
| SciFact 256 KB | 3.295 | 0.81 | 2.81 | 1.94 | bz2-9 3.482, v8 3.461 |
| SciFact 1 MB | 3.687 | 0.72 | 2.87 | 2.05 | v8 3.976, bz2-9 3.837 |

Even the optimistic order-3 plug-in entropy (which assumes
9K-22K context distributions are free) is 1.6-2.8x above the 3x
target bits/byte. Published ceiling systems confirm the scale
dependence: CMIX reaches 1.17 bpb only on 100 MB at KB/s speeds
and degrades to 1.63 bpb on 152 KB; no known system reaches
0.72-0.93 bpb on 64 KB-1 MB segments of unseen text at any speed,
and the ones approaching it on huge corpora sacrifice encode and
decode by orders of magnitude. **3x ratio at segment scale is
information-theoretically out of reach; claiming it would be
fabrication.**

Real ratio ceiling and target: beat best-known ratio at segment
scale (bz2-class and above: v8 already beats bz2-9 at SciFact
1 MB, 3.976 vs 3.837, and is within 0.3-1.4% elsewhere) while
holding encode >=3x-class and pushing decode toward zstd-class.
That is the honest superiority frontier: **best-known ratio +
3x encode + decode redesign**, not 3x on all fronts.

## Prototypes measured (A/B, both corpora)

### P1. Model inheritance across segments (reproduction) — VIABLE
Consecutive 256 KB segments; offspring clustering initialized from
parent prototype distributions ("genes"), mutated by 2 or 4
re-clustering iterations, vs cold 12-iteration clustering.
Fitness = exact total bits incl. table/selector cost.

| Segment | cold 12 iter bytes | inherit 2 iter | inherit 4 iter |
|---|---:|---:|---:|
| docs seg1 | 56083 | 56145 (+0.11%) | 56111 (+0.05%) |
| docs seg2 | 53027 | 52997 (-0.06%) | 52993 (-0.06%) |
| SciFact seg1 | 74692 | 74646 (-0.06%) | 74648 (-0.06%) |
| SciFact seg2 | 74077 | 74076 (-0.00%) | 74167 (+0.12%) |
| SciFact seg3 | 74233 | 74229 (-0.01%) | 74291 (+0.08%) |

Clustering wall time ~4x less (2 vs 12 iterations, Python harness
0.05-0.06 s vs 0.18-0.26 s per segment). Ratio neutral (±0.11%),
re-adaptation mostly removed. Encode end-to-end gain is bounded
because SA-IS dominates encode; still a real nonlinear term for
multi-segment objects. **Keep as design; integration next round**
(needs encoder state across blocks in native API + bit-exact
reference mirror; not integrated in v0.10.0, not claimed).

### P2. Evolved table quanta (genetic mutation/selection) — DROPPED
Coordinate-descent mutation of stored qt genes (q ±1 per
cluster/symbol), fitness = exact total bits, 1 round at 64 KB:
docs gain 0.06% bytes, SciFact gain 0.06%, at 768-912 fitness
evaluations. Even with incremental C delta evaluation the ceiling
is ~0.1% ratio. **Dropped by numbers.**

### Also measured and dropped this round (research doc)
LZP prefilter on text (ratio-neutral all parameters; kept only as
screened repetitive-data path), adaptive correction on clustered
tables (neutral), prev-symbol-class contexts (worse), segment
splits (worse), PAQ-lite bit-context model (ratio 2.0-2.5, far
below BWT path), MTF variants M1FF/move-half/transpose (worse),
16/32 LF chains and 16 rANS streams (slower than 8).

## Verdict summary

- Autopoietic framing maps cleanly onto the existing architecture;
  several mechanisms are already shipped in substance (segment as
  cell producing its own model boundary, symbiosis path choice,
  screening homeostasis, stigmergic traces, self-repair refusal).
- Inheritance is the viable new mechanism (prototyped, ratio-neutral,
  re-adaptation removed); immune-memory dictionary is viable at
  fabric level; evolution of table genes and plasticity primary
  models are measured drops.
- 3x encode: near/over, extendable. 3x decode: needs symbolization
  redesign, not tuning. 3x ratio at segment scale: impossible,
  proven by measured entropy; real target is best-known ratio at
  3x-class encode with decode redesign.

## v0.11.0 integration verdict (2026-12-26)

All three named levers integrated into unified v9:
inheritance (genes across segments, mutation, selection by
measured bits — encode +2-7% inheritance-only at +0.05%
bytes, selection recovers ratio), decode symbolization
redesign (fused run/literal tokens 0.39/byte; decode v8-class
42-44 MB/s, 1.25x-lzma6/55 MB/s target missed — serial
inverse-MTF expansion + LF walk bind, not symbol count), and
immune-memory dictionary at fabric level (tenant-isolated,
versioned, apoptosis prune; held-out -15.7% stored bytes).
Superiority gate passes nowhere; ARCHIVAL stays lzma;
0.11.0 not 1.0.0. Next bottleneck: parallel inverse-MTF /
LF-walk redesign or BWT-free symbolization.

## v0.14.0 cyclic logic formalization (2026-12-26)

Cyclic logic = feedback architecture where each cycle's output
model primes the next: inheritance genes across segments,
immune-memory dictionary across objects, consolidation across
tiers, adaptive correction within streams. Entropy of the
source cannot be eliminated (lossless lower bound = conditional
entropy); cycles minimize redundancy toward that bound.
Measured: sequential 64 KB docs chunks with dictionary from
prior chunks converge to ~-9% cumulative stored bytes vs cold
after 3-5 cycles (8.7% at cycle 7). Cold single-object
superiority and cyclic/fabric superiority are distinct claims;
only the former gates ARCHIVAL promotion.
