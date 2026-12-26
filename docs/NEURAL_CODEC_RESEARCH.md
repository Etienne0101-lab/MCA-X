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
