# Neural Codec Research — neural-arith v2 (v0.6.0)

Goal (Stephen's directive): bring MCA-X neural arithmetic coding encode
time to **parity with LZMA** without giving up exact lossless
reconstruction, deterministic cross-platform output, or the
pure-Python fallback. v1 (pure-Python PAQ-style MLP, online SGD per
bit) measured ratio 2.008 vs LZMA 1.954 on an 8 KB real-doc sample
but encode 2,435 ms vs LZMA 2.95 ms (~800x slower).

## What the literature actually buys

### ANS / rANS / tANS (Duda)
Asymmetric numeral systems approach arithmetic-coding ratio with
table/multiplication-based coding and support interleaved parallel
streams ([interleaved entropy coders](https://ar5iv.labs.arxiv.org/html/1402.3392),
[efficiency of ANS encoders](https://arxiv.org/pdf/2201.02514)).
**Decision: not adopted as the entropy coder.** ANS is LIFO: an
adaptive online model (encoder and decoder must replay the same
learning trajectory) would need every symbol's probability stored or
a second pass, negating the speed win for this architecture. A
carry-less binary range coder (Subbotin, byte renormalization) gives
the same adaptive-model semantics at a few operations per bit.
Interleaving is instead applied at block level (independent 1 MiB
blocks, deterministic framing).

### PAQ / cmix context mixing, SSE/APM, match models
PAQ-family speed comes from a small fixed set of contexts, integer
state/probability tables, logistic mixing in the stretch/squash LUT
domain, fixed-point weights, secondary state maps (SSE/APM), and
match models — not from floating-point neural nets
([context mixing overview](https://www.edgepedia.org/context-mixing),
[PAQ9A](https://github.com/FS-make-simple/paq9a)).
**Decision: adopted as the core model.** v2 is an integer logistic
mixer: 8 context tables (orders 0/1/2/3/4, sparse order-6, word,
sparse), match-expected and bias inputs (10 inputs), stretch/squash
LUTs, online integer weight updates, two APM refinement stages.
No floats in the hot path.

### NNCP / DeepZip / FineZip-class neural compression
Large neural compressors reach excellent ratios but are orders of
magnitude too slow for LZMA parity — inference cost per symbol
dominates ([PAC-DAC'23 discussion](https://kanonjz.github.io/academic/share/pac-dac23.pdf),
[neural compression survey](https://journal.hep.com.cn/fcs/EN/10.1007/s11704-024-40300-5)).
**Decision: distill, don't deploy.** The usable lesson is that a
learned/contextual probability model beats static tables; v2 keeps
that in integer LUT form (model distillation to tables + online
fixed-point weights) instead of a network.

### Float determinism
Cross-device float non-determinism breaks exact decode unless the
model is quantized/integer ([device-independent neural compression](https://nathan.rs/posts/tunazip/)).
**Decision: integer-only model.** The C accelerator and the
pure-Python reference produce **identical bytes** (tested both
directions); the reference is the fallback when the accelerator is
absent, with clear status reporting.

### LZ + entropy hybrids (zstd/FSE, LZMA itself)
zstd shows table-driven entropy coding + an LZ front-end is the
speed architecture ([zstd](https://github.com/meta/zstd)); OpenZL
generalizes format-aware preprocessing
([OpenZL](https://pdfs.assets.alphaxiv.org/2605.09928v1.pdf), already
an optional MCA-X codec). LZMA preset 6 encodes at only ~2 MB/s,
which makes parity plausible for a lean native context mixer.
**Decision: adopted.** v2 adds an LZ77 front-end (hash-chain match
search, lazy evaluation, LZMA-style repeat offsets rep0–rep3,
price-aware candidate scoring) in front of the context mixer.
Matched bytes skip the per-bit model entirely — measured, this is
where most of the speed comes from; the mixer codes literals,
flags, lengths and offsets.

## Measured design iterations (reference VM, AMD EPYC, 4 vCPU)

1. Pure bit-wise context mixer (9 contexts, large tables):
   ratio 2.93 on repo docs, 0.37 MB/s — cache misses on ~7 MB of
   probability tables dominate.
2. Packed prob+count entries, smaller tables, per-byte context
   hashes: 1.5 MB/s, ratio fell (hash collisions).
3. LZ hybrid + mixer literals: 3.9–7.4 MB/s, ratio within 5–12%
   of LZMA-6. Offset bits were the largest token cost (~15
   bits/match) → repeat offsets + price-aware candidate scoring.
4. Tuning: chain tries 256, faster counter adaptation, mixer
   learning-rate and APM-rate tuning, match-acceptance threshold
   by estimated token price. Extra contexts (orders 7/8) gave no
   ratio gain and cost speed — rejected by measurement.
5. Small-input overhead was table zeroing (~3.4 MB/block):
   thread-local model reuse with touched-entry reset (output bytes
   unchanged) cut 8 KB encode from ~11 ms to ~4 ms.

## Result (SciFact text corpus, distinct, median of 5, warmup)

| size | codec | ratio | encode MB/s | decode MB/s |
|---:|---|---:|---:|---:|
| 8 KB | neural-arith v2 | 2.457 | 2.18 | 2.27 |
| 8 KB | lzma6 | 2.453 | 2.51 | 59.4 |
| 64 KB | neural-arith v2 | 2.877 | 2.98 | 4.01 |
| 64 KB | lzma6 | 2.966 | 2.68 | 32.2 |
| 256 KB | neural-arith v2 | 3.113 | 2.90 | 5.55 |
| 256 KB | lzma6 | 3.291 | 1.97 | 36.9 |
| 1 MB | neural-arith v2 | 3.378 | 2.14 | 7.43 |
| 1 MB | lzma6 | 3.683 | 1.65 | 47.2 |

Full table incl. lzma1/zstd/bz2: BENCHMARKS.md, reproducible via
`MCA_X_BENCH_CORPUS=<text> python3 -m mca_x.mxmf.benchmark --codec-parity`.

**Verdict, honestly:** single-thread **encode-time parity with LZMA
preset 6 is met and exceeded at 64 KB and above** (1.1–1.5x faster),
and 8 KB is within ~15% (overhead-dominated). **Ratio parity is not
met**: neural-arith v2 trails LZMA-6 ratio by ~3% at 64 KB and
~8–9% at 256 KB–1 MB on SciFact. The bottleneck is token-price
optimality: LZMA's optimal parser + literal/offset context modeling
extracts more from the same matches; closing the gap needs a
price-based optimal parser (DP over token costs) and richer
offset/length contexts, at some encode-speed cost. Until the
measured gate (ratio >= lzma6 AND encode <= lzma6) passes,
`ARCHIVAL` stays on lzma and neural-arith v2 is the named candidate,
explicit-request only (`codecs.neural_archival_gate`).

Parallel block encoding (1 MiB blocks, deterministic framing,
parallel output == serial output) is implemented; on this VM
(1.5 shared CPUs) 2 workers gave ~1.26x at 4 MB and 4 workers were
slower — scaling beyond that is unproven here and must be measured
on the deployment host. Decode is 2–3x faster than encode but far
slower than LZMA decode; that asymmetry is inherent to adaptive
context mixing and is stated, not hidden.

## v3 optimal parser (v0.7.0)

Stephen's directive: build the optimal parser to close the ratio
gap. Design: forward DP shortest-path over literal/match/rep
tokens with true bit prices (1/256 bit, integer-log price table,
identical in C and Python) from a frozen snapshot of the adaptive
flag/length/offset tables, refreshed every 4 KiB segment, plus
EMA literal class prices measured from actual literal bit costs
during emission (the mixer itself is too expensive to price
exactly per DP position; class EMA by prev-byte/byte class and
match-expected equality was the measured compromise). Rep-state
is carried on the best path per position (LZMA optimum-array
style): optimal under the snapshot prices + that approximation,
not under the true adaptive trajectory — stated plainly. Decoder
needs no prices. Grammar changes that paid, each A/B measured at
256 KB on docs + SciFact: tiered length coder; LZMA-style
pos-slot offset coding with length-class slot contexts and
aligned low-4 bits (offset cost was the v2 bottleneck at ~15
bits/match); state x pos-state x prev-byte flag contexts; rate-5
adaptive tables (+1.5-2%, largest grammar win — slower
adaptation, less noisy probabilities); 4 KiB price segments
(+0.7-1.5% vs 32 KiB; 1-2 KiB marginally better ratio, slower);
hash6 chain + hash4 short-match chain with aggressive adaptive
breaks (candidate search was 74% of optimal encode time at
1 MB before this); dropping mixer order-4/sparse-6 tables
(ratio-neutral, less cache pressure). Rejected by measurement:
hash3 len-3 matches (DP prices undervalued their true cost),
short-rep token, candidate reuse across positions, DP length
subsets, richer literal price classes (4096 classes hurt),
length contexts by type x pos-state (plain was better).

Result: optimal mode ratio >= lzma preset 6 on SciFact at
8 KB-1 MB and tied on repo docs at 64-256 KB, at ~1.5-2.2x
lzma6 encode time; fast greedy mode (same grammar) encodes
at/above lzma6 speed at 64 KB+ with ratio 2-6% below. The two
modes are the measured Pareto frontier; neither passes the joint
ARCHIVAL gate (ratio >= lzma6 AND encode <= lzma6) broadly, so
ARCHIVAL stays lzma. Full tables: BENCHMARKS.md v0.7.0.
Remaining levers, honestly: a binary-tree match finder
(LZMA bt4 class) to cut candidate-search cost at large windows,
exact literal pricing via frozen mixer snapshot for small
segments, and parallel segment parsing with price/model
checkpointing (currently parallelism is per 1 MiB block only).

## CaSPAC: decode parity + frozen-snapshot/optimal-parse mitigation (v0.7.0)

Stephen's follow-on directives: decode parity with lzma6 at the
very least (superiority in encode and decode the aim), and devise
an innovative method mitigating both ratio loss from frozen
snapshots and encode-time loss from optimal parsing while keeping
both benefits.

### The method: CaSPAC

**CaSPAC — Causal Snapshot-Priced Adaptive-Correction parsing.**
The core move is to make every snapshot *causal*: derived only
from data the decoder has already decoded, so it costs zero
stored bytes, and to pair each frozen snapshot with a cheap
adaptive correction that recovers drift.

1. **Encoder-only causal price snapshot (v3/v4).** DP token
   prices come from adaptive-table state adapted through the
   previous 4 KiB segment. The snapshot is never stored and the
   decoder never needs it; the coding model itself keeps adapting
   online (decoder mirrors it), so there is no frozen-model ratio
   loss at all in the binary-coded formats. The snapshot that
   would cost ratio if stored instead makes optimal parsing exact
   under its price model and cheap: DP inner-loop pricing is
   table lookup, no model simulation per position.
2. **Adaptive correction of snapshot drift.** EMA literal class
   prices measured from actual emission bit costs (shift 3)
   correct the frozen price snapshot during the segment; online
   rate-5 probability adaptation corrects the coding model
   itself. In v5 the correction is explicit: causal CDF tables
   are rebuilt every 4096 symbols from counts that include
   current-segment symbols (encoder records each symbol's
   freq/cum in a forward pass, then rANS-encodes in reverse;
   decoder rebuilds at identical points).
3. **Causal CDF snapshot entropy layer (v5).** Per 64 KiB
   entropy segment, symbol CDFs are frozen from the *previous*
   segment's symbol counts. The decoder recounts the tokens it
   just decoded, so the snapshot is reconstructed, not stored:
   zero snapshot bytes in steady state, and the first segment
   bootstraps from uniform counts plus correction rebuilds.
   Frozen CDFs remove the rANS LIFO objection: 4 interleaved
   rANS streams decode symbols (type / literal / length /
   offset-slot / aligned-low) by coarse-indexed CDF lookup.
4. **Accelerated optimal parsing (accel mode).** Snapshot-priced
   DP with reduced hash6 tries (32) and dominant-match finder
   skip: inside a match of length >= 16, finder search is
   skipped for half its length (rep candidates only). Candidate
   search was 72% of optimal encode time (profiled); accel cuts
   it at a measured ratio cost of ~0.6-1.7% vs full DP.
5. **Decode-fast literal trees (v4).** The context mixer is the
   decode bottleneck (per-bit weight updates). v4 replaces it
   with matched-byte adaptive binary trees (prev-byte-class
   context, direct probability storage clamped 32..4064, rate 5)
   and a dedicated decoder (local range state, inlined adaptive
   bits, memcpy match copy): decode ~4x v3.

Complexity: DP O(seg_len x candidates x lengths) with O(1)
snapshot price lookups; finder chain search dominates encode.
v5 decode O(symbols) with O(1) coarse CDF lookup; correction
rebuild O(contexts x alphabet) every 4096 symbols, amortized
~2 table entries/symbol. Memory: price snapshot ~30 KB, v5
tables ~90 KB, finder chains 8 B/byte of block.

### Ablation (measured, 256 KB unless stated)

Frozen-snapshot ratio loss and its mitigation:
- Fully frozen model (no adaptation, initial probabilities):
  ratio collapses (docs 3.498 -> 2.887, SciFact 3.117 -> 2.563
  at 256 KB) and decode gains only ~10% in v4 form. Rejected:
  a stored trained snapshot would need its bytes counted and
  still lags drift.
- Causal snapshot, no correction (v5, 64 KiB segments): ratio
  3.502 docs / 2.753 SciFact (development corpus), decode
  52-65 MB/s. First-segment uniform bootstrap dominates the
  loss at 64 KB total input (ratio 2.29 docs).
- Causal snapshot + adaptive correction (4096 symbols): ratio
  3.866 docs / 3.034 SciFact, decode 44 / 37 MB/s — correction
  recovers most of the frozen loss at ~15-25% decode cost vs
  frozen-only, still at/above lzma6 decode speed class.
  Correction every 2048 symbols: +~1% ratio, decode drops
  below lzma6; every 8192: -~2% ratio. 4096 is the measured
  joint optimum. Delta-encoded stored snapshots were not
  needed: causality makes snapshot bytes zero, strictly better
  than delta coding a stored snapshot.
- Segment size: 16 KiB causal segments improve frozen ratio
  (3.631 docs) but correction at 64 KiB beats it (3.866) with
  fewer rebuilds; 64 KiB + correction chosen.

Optimal-parse encode loss and its mitigation:
- Greedy (fast) vs full DP (balanced/optimal): DP +3.5-4.5%
  ratio at ~2.5-3.5x encode time.
- Tries 256 -> 64 alone: ratio-neutral, encode ~neutral
  (adaptive chain breaks already prune).
- Accel (tries 32 + dominant-match skip): encode 1.35-1.55x
  faster than full DP, ratio -0.6% (SciFact 256 KB) to -1.7%
  (docs 256 KB) vs full DP, still +1.5-4% ratio vs greedy.
- Candidate reuse across positions: -1 to -1.7% ratio, rejected
  earlier. DP length subsets: neutral, rejected.

Entropy layer: byte-wise rANS with causal frozen CDFs vs
carry-less binary range coder at equal tokenization (v5 vs v4,
greedy, 256 KB): decode 44 vs 33 MB/s (docs), 37 vs 26 MB/s
(SciFact); ratio -4% / -2.7% (symbol grammar + CDF lag vs
per-bit adaptive trees). tANS/FSE alias tables were not needed:
coarse-indexed rANS CDF lookup already reaches lzma6 decode
class; FSE table-build cost per segment would exceed the
correction-rebuild budget. SIMD probability ops: not used —
the rANS/coarse-lookup path is scalar and already at parity;
match copy is memcpy. Parallel block decode/encode: independent
1 MiB blocks, output identical to serial (tested); single-thread
numbers are primary.

### Triple-parity verdict

No single mode achieves ratio >= lzma6 AND encode <= lzma6 AND
decode <= lzma6 simultaneously at 64 KB/256 KB/1 MB on both
corpora. The measured Pareto frontier (BENCHMARKS.md v0.7.0
CaSPAC): optimal wins ratio only; decode-fast wins encode +
decode only; balanced/accel sit between. ARCHIVAL stays lzma;
the triple gate in `codecs.neural_archival_gate` evaluates every
mode and reports per-mode pass/fail. Bottleneck, profiled:
ratio needs the context mixer / per-bit adaptation that decode
speed forbids, and optimal parsing needs candidate search that
encode speed forbids; CaSPAC moves both frontiers but does not
collapse them into one mode.

## v0.8.0 — unified mode: collapsing the frontiers (2026-12-26)

Synthesis shipped as format v6 / mode "unified" (default neural
mode): v4 token grammar + matched-literal adaptive binary trees
(ratio), accelerated optimal DP (hash6 tries 32, dominant-match
finder skip 24, 17/16-bit hash tables, cached offset prices) for
encode, binary rANS entropy (8 interleaved streams, 64 KiB
segments, encoder records (freq,cum) per adaptive bit, decoder
replays identical model) replacing the range coder for decode.
Host-native build (-march=native, portable fallback) measured
~20% decode gain. Result: closest single mode on all three
metrics, triple gate still NOT passed broadly (BENCHMARKS.md
v0.8.0: ratio -0.9..-2.2%, decode -27..-28% vs lzma6 at >=64 KB,
encode parity only at 64 KB). ARCHIVAL stays lzma.

Measured ablations / rejected mechanisms (median-of-5, exact):
- Symbol grammar (type/length/offset CDF + binary literals):
  decode near parity (docs 256 KB 39.6 vs lzma6 42.3 MB/s) but
  ratio collapsed (3.287 vs 3.553); richer contexts/decay worse.
- Literal-symbol CDF hybrid: decode +~15% over binary, ratio
  loss large (docs 3.35-3.45). Rejected.
- Tree-symbol rANS (2-3 adaptive bits as one CDF symbol, exact
  product frequencies): ratio preserved (3.534 vs 3.535), decode
  slower (24.4-27.0 vs ~28.8 MB/s); adaptation overhead ate step
  savings. Rejected.
- Literal mixing (dual-tree, APM, order-2 hash): 0..+0.4% ratio,
  decode worse; order-2 hurt ratio. Rejected.
- Finer literal contexts (prev-byte shift <4), matched-always,
  rate !=5, DP segment >4 KiB, streams 2/4 vs 8, finder
  insert-step 2 (ratio-disastrous), PGO (no gain): rejected.
- Parse quality ceiling: full DP + tries512 + no chain breaks +
  candidate cap32 + length cap512 + minlen3: ratio docs 3.575,
  SciFact 1 MB 3.651 — still below lzma6 ratio at 3-5x encode
  cost. Ratio gap is model/grammar, not parse search.
- Encode profile (SciFact 1 MB): find_candidates ~66% of encode;
  offset-price caching removed repeated price_offset3 calls.
- bz2 (BWT) ratio beats unified/lzma6 on SciFact (3.837 at 1 MB)
  at ~16 MB/s decode; BWT/context-sorting literal segments and
  suffix-array candidate generation remain unimplemented future
  work, not claimed.

## v0.9.0 — BWT literals + SA candidates + cheaper decoder (2026-12-26)

Bar raised by Stephen: "I want lzma-6 to be a basement level
Benchmark that we soar past." Parity gate (all >= lzma6) and
superiority gate (ratio +3%, encode 1.5x, decode 1.25x) are in
code (`codecs.neural_archival_gate`) with explicit margins;
ARCHIVAL promotion requires superiority broadly. Ceiling
codecs lzma9|EXTREME, bz2-9, zstd-19 added to the table.

### Research basis

- BWT clusters similar contexts; bzip2 pipeline is BWT -> MTF
  -> zero-RLE -> Huffman (https://unseel.com/cs/burrows-wheeler-transform,
  https://flyfishnwa.com/burrows-wheeler-compression-algorithm-guide.html).
  bzip3 keeps BWT with larger blocks, an LZP/PPM-style prefilter
  and context-mixing arithmetic coding instead of Huffman
  (https://geekoven.net/guides-tutorials/how-bzip3-compares-with-bzip2-xz-and-zstd-in-practice/,
  https://deepwiki.com/iczelia/bzip3/2.3-arithmetic-coder).
- Longest previous factor from SA+LCP: best previous occurrence
  is the nearest SA neighbour above/below with SA value < i
  (https://algorithm.tamnd.com/longest-previous-factor/);
  Kasai LCP is O(n) (https://learn.oryontechnology.com/en/m08-algoritmos/13-arrays-de-sufijos/).
- SA-IS (Nong-Zhang-Chan) is linear-time induced sorting over
  LMS suffixes (https://crvscience.com/wiki/nong-zhang-chan-sa-is,
  https://algorithm.tamnd.com/sa-is/).
- Interleaved rANS streams exploit superscalar/SIMD throughput
  (https://arxiv.org/pdf/1402.3392).
- Inverse BWT LF walk is cache-miss bound; multiple
  simultaneous chains / super-alphabet steps cut the cost
  (https://www.readpipe.org/posts/f15b4314-f08a-42a7-869b-1fcb7f520a54).

### Prototypes and ablations (measured, keep/drop)

1. **BWT ratio path — kept.** Present-alphabet MTF + zero-run
   symbols. Entropy A/B (ideal bits): causal snapshot CDF
   (512-symbol rebuild, prior counts 500/(s+2), 3/4 decay)
   docs64 2.826 / docs256 3.549 / SciFact64 3.073 /
   SciFact256 3.435 / SciFact1M 3.925. Per-symbol adaptive
   tracking simulated slightly better but every O(1) decay
   approximation measured collapsed it: donor-from-largest
   churns toward uniform (docs64 ratio 1.71), rotation decay
   is winner-take-all (1.46). Snapshot CDF is also the cheaper
   decoder. BWT symbol contexts (prev-class 2/3) hurt
   (-0.6..-1.2%). Direct BWT-byte order-1 CDF was poor
   (docs256 3.08). Smaller hybrid segments hurt (docs256:
   whole-block 3.54 vs 64 KB segments 3.04) — segment stays
   the 1 MiB block.
2. **SA candidates — kept for LZ path + screening.** SA-IS
   construction 9.6-11.5 MB/s vs prefix-doubling radix
   3.8-8.6 MB/s; one SA shared by BWT, LZ candidates and the
   screen. SA-neighbour candidates (24 each side, LCP-bounded,
   Pareto, cap 8) + accelerated DP: LZ path ratio docs64
   2.61 / SciFact64 2.81, decode 25-44 MB/s, but DP encode
   only 0.8-1.8 MB/s — encoding both paths unconditionally
   dragged unified encode to ~1.2 MB/s. Sampled mean
   longest-match screen (every 64 B, threshold 24; text
   corpora measure 6-12, repetitive classes 889-1016) skips
   the LZ DP when BWT is predicted to win; otherwise smaller
   actual payload kept. Unified encode with screen:
   7.2-8.2 MB/s.
3. **Cheaper decoder — kept, partial.** Symbol-level grammar
   (LZ path) and snapshot-CDF symbols (BWT path) replace
   per-bit adaptive replay: v7 decode 31-33 MB/s at
   64 KB-1 MB vs v6 unified 18-31 MB/s; 8 LF checkpoints
   stored in the BWT header make inverse BWT 8 interleaved
   chains (prototype 44 -> 273 MB/s at docs256 for the walk
   alone; symbol decode dominates end-to-end). 8-stream
   unrolled symbol decode + finer coarse CDF table: SciFact
   decode ~30 -> ~34 MB/s in harness runs. Still below lzma6
   decode at 256 KB+ (0.81-0.87x): ~0.6 symbols/byte at
   ~55 ns/symbol is the binding constraint.

### Unified v7 verdict

Full tables in BENCHMARKS.md v0.9.0. Encode soars
(2.6-4.4x lzma6 at >=64 KB, stretch 2x+ met). SciFact ratio
soars at 256 KB (+4.0%) and 1 MB (+6.4%, beats bz2-9 ratio
3.922 vs 3.837 with decode 33.2 vs 17.0 MB/s), near-soar at
64 KB (+2.5%). Docs ratio parity-class (+0.1% 64 KB, -1.3%
256 KB; bz2-9 2.856/3.602 and lzma9e still ahead there).
Decode parity-class at 64 KB (1.03-1.08x), below basement
larger. Parity gate passes at 64 KB both corpora;
superiority gate not passed broadly — ARCHIVAL stays lzma.
Next bottleneck: BWT symbol decode cost and docs-corpus
ratio (LZP-style prefilter before BWT, as in bzip3, is the
named next lever; not implemented, not claimed).

## v0.10.0 — LZP prefilter + cheaper BWT decode + clustered CDFs

Stephen's round: LZP prefilter before BWT (docs ratio) + cheaper
BWT symbol decode (decode >= 1.25x lzma6 all sizes), superiority
gate ratio +3% / encode 1.5x / decode 1.25x vs lzma6 basement.
Plus folded commission: biomimetic autopoiesis viability +
honest 3x analysis (docs/AUTOPOIETIC_CODEC.md).

### Research citations
- bzip3 pipeline: optional LZP preprocessing before BWT +
  order-0 context-mixing arithmetic coder; LZP dictionary
  2^18 entries, min match 40, 0xF2 match marker, context hash
  (ctx>>15 ^ ctx ^ ctx>>3) & mask; LZP applied only if it
  reduces block size. https://deepwiki.com/iczelia/bzip3/2-compression-algorithm
  https://github.com/ppisar/bzip3
- Interleaved rANS: multiple entropy coders interleave without
  extra metadata, enabling superscalar/SIMD decoding (Giesen,
  arXiv:1402.3392). https://ar5iv.labs.arxiv.org/html/1402.3392
- Autopoiesis / NCA / context-mixing ceiling: see
  docs/AUTOPOIETIC_CODEC.md sources.

### Decode profile first (v7, median phase timers)
Docs 256 KB total 7.67 ms: symbol pass 2.65 ms (35%, rebuild
0.38 ms inside), inverse MTF 3.04 ms (40%), LF walk 1.97 ms
(26%). SciFact 1 MB: sym 9.42 / MTF 11.23 / LF 9.97 ms.
Inverse MTF is the biggest cost, then symbol pass, then LF.
MTF position distribution: pp<16 for 85-92% of literals.

### Lever 1: LZP prefilter — ablation verdict: neutral on text
LZP (4-byte context hash, table 2^16/2^17/2^18/2^20, min match
12/16/24/32/40/64, 0xF2 escape/length stream) feeding BWT:
- Docs 64 KB: v7 BWT 22812 B; best LZP (min40) 22799 B
  (+0.1% ratio); min12-24 worse (23029/22924/22838 B).
- Docs 256 KB: v7 75120 B; best LZP (min64) 75008 B (+0.1%);
  min12 76487 B, min16 75755 B (worse).
- With clustered CDFs: LZP32 neutral both corpora all sizes;
  LZP16 worse. Hash size ratio-neutral, larger slower.
- Decode LZP+BWT slower than BWT alone on text (extra pass).
BWT already captures the redundancy LZP removes on text;
bzip3's LZP pays on pathological long repetitions. Kept as
screened path: unified tries LZP only when transformed stream
< 90% of input, actual-size choice among {ctx-bwt, lzp+ctx-bwt,
lz}; explicit lzp-bwt mode always available. Repetitive class:
64 KB repeated docs lzp+ctx-bwt 4127 B vs ctx-bwt 5868 B vs
lz 4674 B. SciFact/docs ratio never regresses by construction.

### Lever 2: cheaper BWT decode + two-pass clustered CDFs
Symbolization/model experiments (exact-bit accounting):
- Snapshot CDF 512 near-optimal order-0; adaptive KT +0.4%;
  order-1 prev-class ideal +1.5% but adaptation eats it.
- Packed zero-run symbols, direct L bytes, MTF variants
  (M1FF/move-half/transpose), RLE1 prefilter, reversed BWT,
  freq-init MTF: all worse or neutral, dropped.
- Byte-identity prev-byte contexts: accounting illusion
  (decoder cannot know symbol type before decoding); decoder-
  known variant collapses ratio. Dropped, documented.
- Two-pass windowed CDF ideal: -1.7 to -2.5% bytes vs KT.
  Realizable form: cluster 128-symbol window distributions
  into K prototypes (integer cross-entropy-cost assignment,
  12 iterations), store 6-bit code-length quanta tables +
  3-bit selectors. Sweep: W128, K=1 (nsyms<16K) / 4 (<98K) /
  8, streams 8 (16 measured slower + header), LF chains 8
  (16/32 slower), iterations 12 (6 worse ratio, 20 no gain).
- Adaptive correction on clustered tables: neutral, dropped.
  Prev-symbol-class contexts: worse. Segment splits: worse.
Decode engineering kept: stored tables (zero counts/rebuild in
symbol pass), alias slot->symbol lookup, 8 interleaved rANS
streams unrolled by round, branchless renorm (max 2 bytes),
uint8 inverse MTF with SIMD shuffle front-16 (memmove above),
fused occurrence counting, packed (lf,byte) LF entries,
8 checkpoint chains with prefetch-ahead.
Result: decode 41-45 MB/s at 64 KB-1 MB (v7 31-33), ratio
-0.7 to -2.4% bytes vs v7 snapshot path across sizes/corpora.

### Unified v8 verdict
Full tables BENCHMARKS.md v0.10.0. Encode 2.3-3.3x lzma6
(superiority floor passed everywhere, 3x class at 1 MB).
SciFact ratio +2.8/+5.0/+7.8% (64 KB near, 256 KB/1 MB over
+3%; beats bz2-9 ratio at 1 MB). Docs ratio +0.3/+0.4%
(parity-plus, +3% missed by ~2.6 points; bz2-9 still ahead
docs). Decode 1.46-1.57x at 64 KB (over 1.25x), 1.12-1.22x
at 256 KB, 1.01x at 1 MB (missed; lzma6 decode scales up
with size, BWT per-symbol chains do not). Parity gate passes
>=64 KB both corpora; superiority gate NOT passed broadly —
ARCHIVAL stays lzma, version 0.10.0 not 1.0.0.
Next bottlenecks named: docs ratio ceiling of BWT+MTF
symbolization (bz2-class, ~+0.4% over lzma6 docs) and
per-symbol serial decode at large sizes. Autopoietic
analysis + inheritance prototype + honest 3x bounds:
docs/AUTOPOIETIC_CODEC.md.

## v0.11.0 — fused tokens, inheritance, dictionary priming

Research basis: zstd dictionary training for small/related
objects (dictionary gains concentrate in first KBs; identical
dictionary required at decode — facebook/zstd wiki);
artificial immune systems / clonal selection / immune memory
(IEEE TechNav AIS topic) for antibody fitness + apoptosis;
interleaved rANS (Giesen 2014, arXiv:1402.3392) for stream
ILP. Measured drops: prev-literal-class contexts (table
overhead > gain), LZP table priming from dictionary (BWT
already captures redundancy; -1.5..+0.5%), substring-only
dictionary (weak vs BWT; excerpt antibodies win, -15.7%
held-out). Fused-token entropy: run/literal near-independent,
factorized tables lose 0.4-0.6% vs v8 joint symbols.

## v0.13.0 decode-wall: jump pointers over LF chain

Inverse BWT is a dependent-load chain; interleaving 16 checkpoint
chains hides latency but each step still costs a random load.
Composing the LF permutation with itself (jump pointers, as in
pointer-jumping / list-ranking parallel algorithms) trades a
sequential-write build pass for 4 output bytes per walk load.
Measured profile shares and ablations in BENCHMARKS.md v0.13.0.
No format change: checkpoints, tokens, and ratio untouched, so
legacy streams decode faster with the new decoder.

## v0.14.0 header entropy: the header was the redundancy
Clustered-CDF BWT payload already beat bz2 payload; raw quanta
tables + selectors (~470 B docs 64 KB) ate the win while their
conditional entropy is far lower. Two-pass entropy-coded header
(freq tables as quanta under adaptive exact-prev rANS, quanta
under prev-bucket contexts, selectors adaptive) cut header to
356 B and moved docs ratio from ~-0.1% to +1.59/+2.35% vs
lzma6. Dropped by measurement: secondary contexts, prev-adaptive
mixture, substring substitution, finer path choice, PPM, quanta
capping, selector Viterbi smoothing, jump pointers on ctx path.
Entropy cannot be eliminated; redundancy vs conditional-entropy
estimates is the metric (BENCHMARKS.md v0.14.0).

## v0.15.0 fused-ctx: freq-floor waste and the decode wall

Fused tokens cut entropy symbols 0.61 -> 0.39/byte, but at
12-bit rANS precision the 836-token alphabet's freq floor
(min freq 1 per token) wastes 836/4096 = 20% of probability
mass, costing ~2.5% ratio vs ctx symbols (measured). 14-bit
precision cuts the waste to 5% and fused bytes match ctx
within 0.01-0.11% at 256 KB while keeping the token-count
decode advantage. Two-level alias (4096 coarse entries +
cum adjust) avoids the 14-bit alias build/cache cost
(+~4% decode measured). Finer run/literal classes (exact
<=15 / <=31) shrink raw extra bits ~60% vs v9 classes;
factorized tables in the entropy-coded header remove v9's
raw table/selector overhead. Remaining decode shares:
fused rANS+expansion ~60%, LF build ~14%, LF walk ~16%,
header ~4%, alias/setup ~3% (256 KB). LF chain count 8 is
optimal measured (4/16/32 all slower: ILP vs prefetch/cache
thrash); 16 rANS streams slower than 8.
