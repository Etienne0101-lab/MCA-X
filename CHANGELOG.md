# Changelog

## 0.16.0 — MCA-X x PAW integration + cognitive A/B benchmark (2026-12-26)
- Stephen commission: integrate with PAW (Pocket AI Workstation,
  Etienne0101-lab/PAW) for training models using this architecture,
  plus benchmark capacity vs vanilla models. PAW audited from repo:
  Kotlin Android, llama.cpp GGUF, TrainLab norms/F32 AdamW, hashing
  Knowledge RAG, 12-domain AEI curriculum, gated auto-improve,
  localhost OpenAI API. No PAW push; PAW-side Kotlin snippet prepared.
- mca_x/paw/: PawAdapter embedded mode (curriculum/QA ingest with
  epistemic+provenance metadata, evidence context bundles, grounded
  generation with unsupported-conclusion guard, gated TrainLab corpus
  + ChatML SFT export, training-run recording), McaXClient +
  PawModelClient REST clients (env keys only, no Gemma).
- Training-data gate: VERIFIED/OBSERVED + provenance train by
  default; hypothetical/contradicted/unknown/expired/unsourced/
  duplicate excluded and counted.
- mca_x/benchmarks/cognitive_ab.py: vanilla vs MCA-X A/B, same
  model/data/budget, deterministic seeds, paired bootstrap CIs;
  training (loss curve/perplexity/tokens-to-threshold/wall/memory),
  performance (accuracy/multi-hop/unsupported/citation/abstention),
  generation (latency/tokens/groundedness). Local n-gram trainer +
  synthetic dataset = labelled mechanism proof; trainer_fn/model_fn
  plug in PAW TrainLab/QLoRA + on-device model for real claims.
- Mechanism run: gated corpus 6/36 kept, 315 vs 2049 training
  tokens, held-out loss 1.465 vs 1.552, unsupported 0.000 vs 0.667,
  citation 0.778 vs 0.000, accuracy equal (extractive).
- docs/PAW_INTEGRATION.md. Additive only; peak preservation --
  codec/server paths untouched.

## 0.15.0 — Fused-ctx BWT v11 decode lever + peak preservation (2026-12-26)
- Stephen directives: parallel inverse-MTF keeping ctx ratio;
  peak performance maintained/restored throughout (no metric
  regresses below historical peak without measured justification
  + preserved peak path).
- Profile (v10 decode, 256 KB): inverse-MTF expansion 38%,
  rANS symbols 34%, LF walk 14%, LF build 10%, header 4%.
- Native ctx decoder sped up in place (format/bytes unchanged,
  legacy v10 streams decode faster): fused per-window
  rANS+expansion, packed freq/cum, 32-byte SIMD MTF head
  (SSSE3 shuffle + SSE4.1 extract, scalar fallback), uint8 L +
  memset runs, prefetch-next LF walk. Legacy decoder retained
  for full-alphabet segments.
- v11 fused-ctx BWT: fused (zero-run, literal) tokens
  (~0.39/byte) with finer classes than v9 (run exact <=15,
  literal exact <=31; raw extra bits ~60% smaller), factorized
  clustered CDF tables in the v10 entropy-coded header, 14-bit
  rANS precision (freq-floor waste over 836-token alphabet
  20% -> 5% of mass; measured ratio leak at 12-bit), two-level
  alias decode, rc/lc tables. Dropped by measurement: 16/32/4
  LF chains (8 optimal), 16 rANS streams, extra-bit class
  tables, 13-bit precision.
- Peak preservation: ctx-BWT path = segment path 4 + explicit
  `ctx` mode; unified actual-size fused-vs-ctx below 64 KB,
  dict/LZP/LZ screens unchanged; path recorded in metadata.
- Measured (median-of-9, shared-CPU VM, run variance large):
  docs 256 KB ratio +2.37% vs lzma6 (ctx peak +2.38%, loss
  0.01%), SciFact 256 KB +5.95% (ctx +6.07%, loss 0.11%),
  SciFact 1 MB +8.79% (peak exceeded); encode 2.4-3.4x;
  decode medians at 256 KB 1.16-1.43x across runs (around the
  1.25x mark, not robustly above on this VM). Superiority gate
  still not broad (docs ratio <+3%, 8 KB overhead, docs 1 MB);
  ARCHIVAL stays lzma; version 0.15.0 honestly.
- Registry default v11; unified-v10/bwt-v10/... legacy modes;
  v1-v10 streams decodable; benchmark + gate recognize v11.

## 0.14.0 — Entropy-minimized ctx-BWT v10 + cyclic logic (2026-12-26)
- Honest frame: source entropy cannot be eliminated; lossless
  coding is lower-bounded by conditional entropy. Goal =
  minimize redundancy (achieved bpb minus measured conditional-
  entropy estimates). Cyclic logic = feedback architecture
  (inheritance genes, immune dictionary, consolidation) where
  each cycle's output model primes the next, converging toward
  the entropy bound. Measured tables in docs/BENCHMARKS.md.
- Diagnosis: v9 fused tokens lose 0.4-0.6% ratio vs v8 ctx
  symbols; v8 clustered-CDF payload already beats bz2 payload,
  but the raw stored header (quanta tables + selectors) ate the
  win. Header was the redundancy.
- v10: ctx-BWT symbols, tuned cluster schedule (K12/W64 large,
  K6/W96 mid, K4/W128 small), entropy-coded header (quanta
  context-freq tables stored as quanta under an adaptive
  exact-prev rANS model, quanta under those tables, selectors
  adaptive exact-prev), 8 checkpoint chains, packed LF walk,
  uint8 alias. Screened LZP/LZ/dictionary paths by actual size.
- Docs ratio vs lzma6: 64 KB +1.59%, 256 KB +2.35% (was ~-0.1%);
  SciFact +3.66%/+6.03%/+8.67% at 64 KB/256 KB/1 MB. Encode
  2.0-2.8x lzma6. Decode ~0.85-1.04x at 64/256 KB in this
  round's measurements (CPU-shared VM; v0.13.0 reported higher
  under min-of-15). Superiority gate (+3% ratio, 1.5x encode,
  1.25x decode, broadly) still not passed cold: docs ratio and
  decode miss. ARCHIVAL stays lzma; version stays 0.x honestly.
- Cyclic dictionary priming measured: sequential 64 KB docs
  chunks, dictionary from prior chunks, cumulative stored bytes
  -8.7% vs cold after 8 cycles (converging ~-9%).
- Legacy v1-v9 decode preserved; v9 modes remain as
  unified-v9 etc. Native C + bit-exact Python reference.

## 0.13.0 — Decode-wall round + CI zero-dep root-cause fix (2026-12-26)
- Decoder-only v9 ft-BWT optimizations (format/ratio unchanged,
  legacy streams decode faster): 32-bit packed rANS alias, uint8
  L array + memset zero-runs, 4-step LF jump pointers, block-
  fused rANS+expansion. Decode vs lzma6: docs 256 KB 1.41x,
  SciFact 256 KB 1.43x, SciFact 1 MB 1.24x (was 0.90-1.09x).
  Superiority gate still not broad (docs ratio ~0%); ARCHIVAL
  stays lzma.
- CI zero-dependency failure root cause: numpy absence, not
  Python 3.11. Pure-Python KVTC pca_basis returned eigenvalues
  unsorted when numpy eigh unavailable (reproduced Python
  3.11.18 + CI=true + no native/numpy: 1 failure). Fixed with
  sign-insensitive power-iteration convergence and explicit
  descending eigenpair sort. No workflow change needed.

## 0.12.2 — Zero-dependency CI test fix (2026-12-26)
- Root cause of CI test-job failure (run 51986496830, reproduced
  locally without native accelerator): (1) stale version assertion
  (0.12.0 vs 0.12.1) — now asserts mca_x.__version__; (2) explicit
  neural-arith request via fabric refused without native —
  explicit requests now honoured via bit-exact pure-Python
  reference (available_explicit), profile defaults still require
  native with honest fallback; (3) 1.5 MB parallel=serial tests
  (v2/v3/v4-v5/v9) lacked the native-skip guard v6-v8 already had
  — reference optimal encode of 1.5 MB takes >10 min and stalled
  the zero-dependency job; parallel framing remains covered in
  the native-parity job. Correctness assertions unchanged.

## 0.12.1 — CI timing robustness (2026-12-26)
- Native-parity timing assertions (v2/v3/v4-v5/v6/v7/v8 vs lzma6)
  made CI-robust after a shared-runner failure (run 51984653906;
  local portable-build reproduction passed): shared
  `tests/_ci_timing.py` — warmup + min-of-9 estimator applied
  identically to codec and baseline, upper-bound factors doubled
  under `CI=true`, superiority floors relaxed to parity under CI.
  Local margins unchanged; correctness, byte-identity, and ratio
  assertions remain strict everywhere.
- CI native-parity build step now sets `MCA_X_NATIVE_MARCH=0`
  explicitly, matching its "portable baseline" label (previously
  the runner silently built `-march=native`). NOTE: workflow file
  changed — Stephen must re-paste `ci/mca-x-ci.yml` once.

## 0.12.0 — Deployment preparation: ranked defaults + defect fix + runbook (2026-12-26)
- Architecture ranking vs lzma6 basement + bz2-9/zstd19/lzma9e
  ceiling (BENCHMARKS.md): unified v9 + immune dictionary ranks
  first overall (encode 1.9-3.3x, SciFact ratio superior, docs
  parity, decode ~parity; bz2 docs ratio crown at ~half decode;
  zstd19 decode crown, ratio below v9). Profile defaults set to
  highest-ranking measured architecture: BALANCED/DENSITY bytes
  neural-arith unified (native required, honest zlib/lzma
  fallback recorded), immune dictionary enabled in fabric
  profiles (actual-size choice), T3 cold tier neural-arith;
  RESPONSIVENESS identity, LOW-POWER-EDGE zlib deferred,
  ARCHIVAL stays lzma (superiority gate not passed broadly).
  Defaults tested against docs.
- Defect fix: repetitive-input unified encode collapse
  (0.81 -> 4.82 MB/s at 1 MB, ratio -0.5%) via cost-bounded LZ
  DP trial (mean match in (24,256] AND best ratio <4) and LZP
  screen tightened 0.90 -> 0.80; native + Python reference
  mirrored; regression test.
- Optimization: native-lib/registry-report caching; startup
  import 0.29 s, RSS ~35 MB, load smoke 400 req 0 errors
  p50 115 ms p95 196 ms ~105 req/s (rate limit raised;
  default 240/min 429 by design), graceful SIGTERM.
- Deployment package: deploy.sh --dry-run preflight (tested),
  compose MXMF env passthrough, CI final single file (deploy
  dry-run + neural-available assertions), backup/restore drill
  incl. dictionary tables, security checklist, Stephen runbook
  (CI paste -> host -> DNS -> .env names -> deploy -> verify ->
  rollback; STEPHEN-ONLY steps marked, secret names only).
  Docker/APK proof boundary: CI after workflow paste.

## 0.11.0 — Neural-arith v9: inheritance + fused-token decode + immune-memory dictionary (2026-12-26)
- Lever 1 inheritance integration: offspring segments inherit
  parent cluster-prototype genes (2 re-clustering iterations,
  mutation via boosted K=12/16 + finer windows), selection by
  measured bits vs cold-12; encoder-only, decoder unchanged in
  principle (format 9). Ablation 4x256 KB: inheritance-only
  encode +2-7% at +0.05% bytes; selection recovers cold ratio
  exactly. Parallel encode is cold per block (documented;
  parallel=serial with inherit=False).
- Lever 2 decode symbolization redesign: fused (zero-run class
  x MTF literal class) tokens, alphabet 308, extra-bits side
  stream, ~0.39 tokens/byte vs v8 ~0.60 symbols/byte;
  factorized run/literal clustered CDFs; packed-alias rANS;
  two-pass decode (symbol ILP + expansion); 16 LF chains.
  Ratio loss vs v8 0.4-0.6% (target <0.3% missed); decode
  v8-class (42-44 MB/s), 55 MB/s / 1.25x-lzma6 target missed —
  serial inverse-MTF + LF walk is the bottleneck. Prev-literal
  contexts dropped by measurement.
- Lever 3 immune-memory dictionary at fabric level: persistent
  tenant-isolated versioned dictionary (antibodies =
  representative excerpts + recurring substrings, fitness =
  bits saved, apoptosis prune into new versions, old versions
  retained), provenance/epistemic metadata, dictionary-primed
  LZ codec path (dictionary id+version+length in segment
  header; missing/mismatched = clear refusal), API/CLI
  train/report/prune, consolidation integration (never
  auto-merge canonicals), Postgres migration 005, rollback.
  Held-out related docs: -15.7% stored bytes; amortizes after
  ~72 objects; single-object no-regression by actual-size
  choice.
- Measured vs lzma6 basement (BENCHMARKS.md v0.11.0):
  SciFact ratio +2.5/+4.6/+7.2%, encode 1.9-3.3x, decode
  0.94-1.09x at >=64 KB; docs ratio -0.2/-0.1%. Superiority
  gate passes nowhere — ARCHIVAL stays lzma, 0.11.0 not 1.0.0.
  v1-v8 streams decodable; bit-exact Python reference;
  ASAN/UBSAN clean incl. corrupt sweep.

## 0.10.0 — Neural-arith v8: clustered-CDF BWT + LZP + autopoietic analysis (2026-12-26)
- Unified v8 (format 8, default neural): two-pass clustered
  CDF tables (128-symbol windows, K=1/4/8 stored prototypes by
  segment size, integer cross-entropy clustering, 6-bit
  code-length quanta, 3-bit selectors; decoder zero
  counting/rebuilding), screened LZP-prefilter+BWT path
  (tried only when transformed <90% of input; ablation
  ratio-neutral on docs/SciFact at all min-match/hash
  parameters, wins strongly repetitive data), SA-candidate
  LZ path retained, actual-size path choice. Cheaper decode:
  alias symbol lookup, 8-stream unrolled rANS, branchless
  renorm, SIMD inverse MTF, packed LF checkpoint chains.
  bwt/lzp-bwt/lz ablation modes; unified-v7/bwt-v7/lz-v7 +
  v1-v6 legacy decode; bit-exact Python reference;
  ASAN/UBSAN clean incl. 200-flip corrupt sweep per mode.
- Measured vs lzma6 basement (BENCHMARKS.md v0.10.0):
  encode 2.3-3.1x at >=64 KB; SciFact ratio +2.8/+5.0/+7.8%
  (beats bz2-9 at 1 MB); docs ratio +0.3/+0.6%; decode
  1.4-2.0x at 64 KB, 1.20-1.26x at 256 KB, 1.02x at 1 MB.
  Parity gate passes >=64 KB both corpora; superiority gate
  passes SciFact 256 KB, NOT broadly (docs ratio +
  large-size decode) — ARCHIVAL stays lzma, 0.10.0 not 1.0.0.
- Autopoietic commission: docs/AUTOPOIETIC_CODEC.md —
  mechanism-by-mechanism viability mapping from CaSPAC/v7/v8,
  segment-to-segment model inheritance prototype (viable:
  ratio-neutral ±0.11%, ~4x less clustering time; integration
  next round), evolved table-quanta prototype dropped
  (+0.06% gain), honest 3x analysis (encode near/over;
  decode 3x needs symbolization redesign; ratio 3x at
  segment scale impossible by measured entropy bounds —
  real target best-known ratio at 3x-class encode).
- Rejected with measurements: LZP on text, adaptive
  correction on clustered tables, prev-symbol contexts,
  segment splits, PAQ-lite bit model, MTF variants,
  16-stream rANS / 16-32 LF chains (NEURAL_CODEC_RESEARCH.md
  v0.10.0).

## 0.9.0 — Neural-arith v7: BWT + SA candidates + cheaper decoder (2026-12-26)
- lzma preset 6 is now the basement benchmark (Stephen
  directive): parity gate (all >= lzma6) and superiority gate
  (ratio >= lzma6+3%, encode >= 1.5x, decode >= 1.25x) in
  code with explicit margins; ARCHIVAL promotion requires
  superiority broadly. Comparison tables add lzma9|EXTREME,
  bz2-9 and zstd-19 ceiling codecs.
- Unified v7 (format 7, default neural mode): SA-IS suffix
  array shared per segment; BWT + present-alphabet MTF/RLE +
  causal snapshot CDF (512-symbol rebuild) + 8-stream rANS +
  8 LF checkpoints for parallel inverse BWT; SA-neighbor
  candidates (LCP-bounded) + accelerated optimal DP +
  symbol-level token grammar with causal CDF correction;
  sampled mean longest-match screen (<=24) skips LZ DP when
  BWT predicted to win, else smaller actual payload kept.
  bwt/lz ablation modes; unified-v6 + v1-v5 legacy decode;
  bit-exact Python reference; ASAN/UBSAN clean incl. corrupt
  streams.
- Measured vs lzma6 basement (BENCHMARKS.md v0.9.0): encode
  2.6-4.4x at >=64 KB both corpora (soars); SciFact ratio
  +2.5/+4.0/+6.4% (64 KB/256 KB/1 MB, beats bz2-9 at 1 MB);
  docs ratio +0.1%/-1.3%; decode 1.03-1.08x at 64 KB,
  0.81-0.87x larger. Parity gate passes 64 KB both corpora;
  superiority gate NOT passed broadly — ARCHIVAL stays lzma.
- Rejected with measurements: per-symbol adaptive CDF tracking
  (donor churn / winner-take-all), BWT symbol contexts,
  smaller hybrid segments, prefix-doubling SA construction
  (docs/NEURAL_CODEC_RESEARCH.md v0.9.0).

## 0.8.0 — Neural-arith v6 unified mode (2026-12-26)
- One unified mode collapsing the v3/v4/v5 frontiers as far as
  measured physics allows: v4 grammar + matched-literal adaptive
  trees, accelerated optimal DP (tries 32, finder skip 24,
  17/16-bit hash tables, cached offset prices), binary rANS
  entropy (8 interleaved streams, 64 KiB segments). Default
  neural mode; v1-v5 streams still decodable; bit-exact Python
  reference; native build host-native by default with portable
  fallback.
- Measured vs lzma6 (BENCHMARKS.md v0.8.0): ratio -0.9..-2.2%,
  decode -27..-28% at >=64 KB both corpora, encode parity at
  64 KB only. Triple gate NOT passed broadly — ARCHIVAL stays
  lzma, unified explicit-request only. No faked parity.
- Rejected with measurements: symbol grammar, literal-symbol
  CDF, tree-symbol rANS, literal mixing, finer literal contexts,
  insert-step, PGO (docs/NEURAL_CODEC_RESEARCH.md v0.8.0).

## 0.7.0 — Neural-arith v3/v4/v5: optimal parser + CaSPAC decode parity (2026-12-25)
- Price-based optimal parser: DP shortest-path over literal/match/
  rep tokens, prices (1/256 bit, integer log) from a frozen
  snapshot of the adaptive tables refreshed every 4 KiB segment +
  EMA literal class prices measured from actual literal bit costs;
  rep-state carried on the best path per position. Fast greedy
  price-scored mode shares the grammar (Pareto frontier, below).
- Grammar v3: tiered length coder, LZMA-style pos-slot offset
  coding with length-class slot contexts + aligned low-4 bits,
  state x pos-state x prev-byte flag contexts, rate-5 adaptive
  tables, hash6+hash4 match finding with aggressive adaptive
  chain breaks, mixer order-4/sparse-6 tables dropped (A/B
  ratio-neutral). A/B-rejected: hash3 short matches, short-rep,
  candidate reuse, DP length subsets, segments >4 KiB.
- Measured (median of 5, exact verified; BENCHMARKS.md): optimal
  ratio >= lzma preset 6 on SciFact at 8 KB/64 KB/256 KB/1 MB
  (2.457/2.991/3.322/3.685 vs 2.453/2.966/3.291/3.683) and
  essentially tied on repo docs corpus (2.752 vs 2.747 at 64 KB,
  3.725 vs 3.726 at 256 KB), but encodes ~1.5-2.2x slower than
  lzma6; fast mode encodes at/above lzma6 speed at 64 KB+ with
  ratio 2-6% below. Joint gate (ratio >= lzma6 AND encode <=
  lzma6) therefore NOT passed broadly: ARCHIVAL stays lzma,
  neural-arith optimal is the named candidate, explicit-request
  only. Decode improved vs v2 but far slower than lzma decode.
- CaSPAC (Causal Snapshot-Priced Adaptive-Correction), devised
  to mitigate frozen-snapshot ratio loss + optimal-parse encode
  loss: encoder-only causal price snapshots (zero stored bytes,
  coding model keeps adapting), EMA literal-price correction,
  causal CDF snapshots for rANS (previous-segment counts,
  decoder recounts — zero snapshot bytes) with correction
  rebuilds every 4096 symbols, accelerated DP (tries 32 +
  dominant-match finder skip). Format v4: matched-literal
  adaptive trees, dedicated decoder (fast/balanced modes, decode
  ~4x v3, ~0.7x lzma6). Format v5: 4 interleaved rANS streams
  (decode-fast/accel modes; decode parity class vs lzma6 at
  64 KB+, superiority at SciFact 1 MB in final run 48.27 vs
  42.90 MB/s, encode superiority, ratio 8-11% below lzma6;
  8 KB ratio poor from snapshot bootstrap). Triple gate
  (ratio+encode+decode vs lzma6, same mode) NOT passed by any
  mode at any size/corpus: five Pareto modes shipped, ARCHIVAL
  stays lzma. Ablation/design: NEURAL_CODEC_RESEARCH.md.
- Native C accelerator + bit-exact Python references
  (`neural_arith3.py`, `neural_arith4.py`, identical bytes
  tested all modes); v1/v2/v3/v4/v5 streams decodable via
  registry dispatch. Tests: 206 total (9 new v3, 7 new v4/v5).
  CI native-parity job runs v2+v3+v4/v5 tests (Stephen: single
  re-paste of ci/mca-x-ci.yml). No binaries committed.

## 0.6.0 — Neural-arith v2: LZMA encode-time parity (2026-12-25)
- Research-first redesign (`docs/NEURAL_CODEC_RESEARCH.md`): rANS,
  PAQ/cmix context mixing + SSE/APM + match models, NNCP-class
  neural compression (distill to integer LUTs), float-determinism,
  LZ+entropy hybrids. Design chosen from evidence, not hype.
- Neural-arith v2: integer-only logistic context mixer (8 hashed
  multi-order/word/sparse context tables + match-expected + bias,
  stretch/squash LUTs, online integer weights, 2 APM stages) behind
  an LZ77 front-end (hash-chain search, lazy eval, rep0-rep3 repeat
  offsets, price-aware scoring); carry-less binary range coder.
  Native C99 accelerator (`mca_x/mxmf/native/mxna.c`, ctypes,
  `scripts/build_native.py`, Docker + CI build it) with bit-exact
  pure-Python reference fallback (identical bytes, tested).
  Independent 1 MiB blocks; parallel encoding output == serial.
  v1 streams remain decodable; metadata pins model/block/engine.
- Measured (SciFact text, median of 5): encode beats lzma preset 6
  at 64 KB/256 KB/1 MB (2.85/2.88/2.02 vs 2.59/2.11/1.41 MB/s),
  8 KB within ~15%; ratio trails lzma6 by ~3-9% (3.378 vs 3.683
  at 1 MB) — encode-time parity met, ratio parity NOT met.
  ARCHIVAL stays lzma; neural-arith v2 is the gated candidate
  (`codecs.neural_archival_gate`), explicit-request only.
- Tests: 190 total (8 new v2: round-trip, legacy v1, Python/native
  byte identity, corruption, parallel=serial, CI-safe parity).
  CI: new native-parity job (Stephen: single re-paste of
  ci/mca-x-ci.yml). No binaries committed.

## 0.5.0 — Build-out: all unfinished components (2026-12-25)
- Neural arithmetic coding, real: PAQ-style neural context-mixing MLP
  (orders 0/1/2 + hashed embedding, online SGD identical in
  encoder/decoder) driving an exact binary range coder, pure stdlib,
  pinned seed/architecture/hyperparams in codec metadata, SHA-256
  verified, 256 KiB input cap chunked at 32 KiB. Registered
  experimental-archival: explicit request only, never a profile
  default, never the active pathway. Measured (8 KB real-doc sample):
  ratio 2.072 vs lzma 2.028 / zstd 1.948 / bz2 2.087, encode 2,320 ms
  (~700× lzma) — archival profile, honestly labelled.
- KVTC algorithm components (`mca_x/mxmf/kvtc.py`): per-head/channel PCA
  basis calibration (numpy eigh fast path, pure-Python power-iteration
  fallback; basis stored in blob), greedy marginal-gain bit allocation,
  coefficient quantization, entropy coding, attention-output error
  measured. Integrated into SessionKVCache (mode="kvtc", precision
  profiles, exact fallback). 256-token balanced: ratio 2.626, attention
  relative Frobenius 0.054, mean output cosine 0.9986. Live
  model-internal KV still needs a local runtime (host exception).
- Postgres MXMF backend: one fabric logic over a dialect adapter —
  objects/segments (BYTEA)/manifest/tiers/consolidation/metrics/
  artifacts parity with SQLite; migrations 003 (denormalized manifest
  columns + entity table + indexes) and 004 (record_versions TEXT
  repair, HDC table, routing consent, scale indexes); fresh-install
  pgcrypto dependence removed. Integration-tested against real
  PostgreSQL 16.2 locally and pgvector/pg16 in CI; rollback drops
  tables + migration record, re-init reapplies (tested).
- GPU deployment profile: `docker-compose.gpu.yml` — pinned Ollama
  image, NVIDIA device reservation, model-pull init service,
  healthchecks, MCA-X wired via MCA_X_LLM_BASE_URL /
  MCA_X_EMBEDDING_*; driver/Container Toolkit prerequisites documented;
  CI validates rendering of both compose files. GPU execution is a
  host capability.
- Android edge app (`android/`): framework-only Kotlin (no AndroidX, no
  third-party deps) — local SQLite memory with verbatim envelopes,
  offline token search showing epistemic status + provenance, sync
  push/pull with API key encrypted under AndroidKeyStore AES-GCM,
  hardware detection. CI android-build job produces the debug APK;
  compile proof lands with Stephen's workflow paste. Python edge
  client retained. Additive `GET /api/v1/memory/records` sync-pull
  endpoint (reader role, envelopes attached).
- Learned routing finished: RoutingGate auto-enables only when held-out
  accuracy beats deterministic by the configured margin (default 0.05,
  ≥20 examples, deterministic split), auto-disables on regression;
  collection consent-gated (`POST /api/v1/routing/examples`,
  `GET /api/v1/routing/status`); retrieval plan labels the router.
  GRPO/STE/Gumbel remain documented research directions, no code.
- Tensor + HDC promoted: supported status, MCA_X_TENSORS (alias
  MCA_X_EXPERIMENTAL_TENSORS) / MCA_X_HDC config flags, HDC binding
  persistence + query endpoints on SQLite and Postgres, measured
  tensor/HDC benchmark rows.
- Production image installs `production` extras by default (postgres,
  pdf, openzl, zstd, encryption); CI docker smoke asserts OpenZL/zstd
  availability + Fernet round-trip. Bare-metal capability detection
  unchanged.
- Scale: manifest search SQL-filtered on indexed columns (p50 1.96 ms
  at 1,000 objects); vector search exact bounded materialization
  (3,000 scanned, 8 envelopes materialized, top-8 brute-force-identical,
  p50 164 ms SQLite); retrieval p50 48.9 ms at 3,000 records;
  prefilter top-8 overlap 0.875 vs brute force, measured.
- Sweep: every stub/unavailable/experimental/TODO hit built out,
  removed, or reclassified as account/host/optional-dependency
  exception in docs/VERIFICATION.md. No placeholder endpoints, no
  refuse-only interfaces.
- 182 tests (176 local pass, 6 Postgres-gated; Postgres suite also run
  locally against real PG 16.2). CI updated once: test + docker
  (GPU render + extras assert) + postgres/MXMF + android-build.

## 0.4.0 — MCA-X Memory Fabric (MXMF) (2026-12-25)
- Native memory fabric beneath MCA-X (additive mxmf_* tables + filesystem
  content-addressable segments; rollback tested; existing APIs/records
  unchanged). Source-verified audit: docs/MXMF_AUDIT.md.
- MemoryObject schema extending the metadata envelope; codec registry +
  CCO policy (identity/zlib/gzip/bz2/lzma/structured-json columnar/
  delta/zstd/openzl-optional/vector-quant); exact fidelity can never
  receive a lossy codec; canonical objects never stored lossily.
- ACMM explainable priority scoring + logical tiers T0-T4, selective
  segment retrieval (manifest search decompresses nothing), atomic tier
  migration, integrity verification, tenant-isolated compression,
  optional Fernet encryption (fail-closed).
- Consolidation: exact dedup, MinHash near-dup report-only, semantic
  grouping, INFERRED summary derivatives, reversible archival.
- Specialized: TurboQuant-style vector derivatives with recall quality
  gates (not official TurboQuant), local KV cache-boundary infra (not
  KVTC), ZipLLM-principle model artifact repository (byte-exact),
  neural archival experimental/disabled. OpenZL real via optional extra
  (wheel 0.3.0 venv-verified), capability-detected.
- Predictive prefetch (budgeted, auto-disable), hardware detection,
  deployment profiles incl. LOW-POWER-EDGE, Prometheus MXMF metrics,
  /api/v1/mxmf/* endpoints, mca-x mxmf CLI, Postgres DDL 003.
- Benchmark on real repo docs corpus (12 docs/63KB): lzma 2.96x,
  structured-json 2.69x, vector recall@10 0.997@4x / 0.915@8x, CMD per
  profile; honest unavailable/experimental labelling throughout.
- 155 tests (152 local pass, 3 Postgres CI-gated); 28 new MXMF tests.

## 0.3.0 — Metadata-carrying vectors + real-world deployable (2026-12-25)
- MetadataEnvelope on every representation: epistemic status, temporal
  validity/supersession, provenance with append-only derivation chain,
  domain/entities/relationships, layer/importance/ACL, schema+record
  version, content hash, embedding space, integrity metadata_hash.
- Dedicated embeddings table (SQLite + Postgres/pgvector 002): vector +
  envelope JSON + indexed filter columns; both Euclidean and Poincaré
  spaces; idempotent migration/backfill for v0.1/v0.2 databases (legacy
  vectors preserved exactly).
- Lifecycle sync atomic with record writes; stale/tampered vectors
  excluded from search and flagged, never silently served; verify/repair.
- `POST /api/v1/embeddings/search`: metadata-filtered vector search,
  hits return score + full envelope + citation; reranking reads carried
  metadata (no join-back; test-proven).
- Same envelope on tensors (through slice/int8/low-rank), HDC bindings
  (through cleanup/unbind), hyperedges/entities, export/backup/edge-sync
  byte-for-byte.
- Real embedding adapter (OpenAI-compatible: hosted/Ollama/llama.cpp/
  vLLM; batching, retry, dimension validation, env-only keys) + optional
  sentence-transformers extra; hashing = explicit dev/offline fallback
  surfaced in /ready. Gemma embedding models rejected.
- Production config fail-closed (MCA_X_DEV_MODE replaces the old
  auth-disable flag), structured JSON logging, request size/time limits,
  CORS allowlist, security headers, graceful shutdown, /health vs
  /ready, Prometheus metrics.
- Real ingestion CLI+API: txt/md/html/json/csv (+PDF extra), URLs with
  provenance, chunking+overlap, hash dedup, incremental supersede,
  never auto-VERIFIED.
- SSE streaming inference; Postgres+pgvector backend implemented
  (psycopg extra, migration runner, CI-gated integration tests).
- Docker/compose production profile (app+pgvector+Caddy automatic TLS,
  non-root, healthcheck, limits, log rotation), complete .env.example,
  scripts/deploy.sh one-command, backup/restore both backends, CI
  upgraded (test + docker smoke + postgres jobs; re-paste required).
- Real-data eval harness (BEIR format) + fetch script; measured BEIR
  SciFact full test set (5,183 docs/300 queries): P@5 0.133 vs 0.020
  plain dense, recall 0.612 vs 0.096, tokens 278 vs 1,868, plain dense
  faster. Synthetic benchmarks demoted to mechanism/regression, labelled.
- Benchmark v3 (synthetic): metadata vectors vs plain dense — metadata
  completeness 1.000 vs 0.000, stale-hit 0.000 vs 0.460.
- Load smoke found+fixed shared-connection thread-safety bug; 16-client
  smoke: 400 requests, 0 errors, p95 319 ms. 127 tests (3 CI-gated).
- docs/DEPLOYMENT.md runbook.

## 0.2.0 — Demonstrated retrieval advantage (2026-12-25)
- Structured reranking: domain-confidence weight, entity-match boost,
  epistemic weights (VERIFIED/OBSERVED up, HYPOTHETICAL strongly demoted,
  CONTRADICTED excluded unless explicitly requested), temporal-validity
  exclusion for present-tense queries (historical intent keeps expired
  records), provenance-completeness boost, MMR near-duplicate suppression
  (containment similarity so verbose copies cannot crowd distinct evidence).
- Hypergraph expansion into the ranking: records linked via traversed
  entities enter results with a graph-proximity score + explanation;
  graph admission bypasses domain gating but never epistemic/temporal
  exclusion.
- Compact cited evidence context: one structured line per evidence record
  (claim sentence, epistemic status, source, validity) with dedup and
  adaptive assertable-evidence selection, replacing full chunks.
- Unsupported-conclusion guard: asserted claims cite record + source;
  hypothetical/contradicted/expired/unsourced evidence flagged, never
  asserted; abstention when nothing is assertable.
- Benchmark v2: deterministic 280-record / 40-query corpus with realistic
  distractors (wrong-domain, expired, hypothetical, contradicted, verbose
  duplicate, multi-hop, cross-domain) vs conventional flattened-chunk RAG
  on identical corpus/queries/top-k/context cap. Measured: P@5 0.400 vs
  0.200, recall 1.000 vs 0.500, multi-hop 1.000 vs 0.000, citation
  coverage 1.000 vs 0.000, unsupported 0.000 vs 0.667, mean context
  tokens 165 vs 217; per-mechanism ablations in docs/BENCHMARKS.md.
  Synthetic-corpus caveat applies; v1 seeded smoke kept as regression.
- Model-independence test: identical evidence bundle/context through
  extractive and stub OpenAI-compatible adapters, memory unchanged.
- Store read caches (records/embeddings/contradictions, invalidated on
  write). 90 tests.

## 0.1.0 — Founding release (2026-12-25)
- Domain registry: 14 seeded versioned domains with per-domain validators
  (math, software, physics, legal, causal, cybersecurity, chemistry,
  temporal, spatial, generic); invalid states rejected pre-commit.
- Multidimensional memory: typed records, six independent dimensions,
  epistemic statuses, null-until-calibrated confidence, provenance,
  version history, layers 0–5, decay/consolidation, contradiction
  detection, archival, export, deletion (SQLite authoritative).
- Hypergraph: n-ary hyperedges with roles, directed/causal, temporal
  validity, budgeted BFS traversal, causal path discovery.
- Geometric embeddings: Euclidean hashing + Poincaré-ball hyperbolic,
  versioned spaces, incompatibility refusal, embedding router.
- Experimental tensor memory (dense/sparse/slicing/int8/low-rank with
  measured reconstruction error), HDC/VSA, learned routing (off default).
- Domain-gated hybrid retrieval with plans, budgets, traces; domain
  intersection engine with explicit adapters.
- Neuro-symbolic constraint engine: JSON-Schema subset, safe math,
  FSM, logical rules, tool authorization, validity levels.
- Inference gateway: OpenAI-compatible adapters, env-only keys, fallback,
  no-Gemma policy, Nemotron 3.5 Lightning default / MiniMax M3.1 Flash
  fallback, labelled extractive fallback.
- Reasoning orchestrator with prompt-injection fencing and INFERRED-only
  memory updates.
- API gateway: all versioned REST endpoints, OpenAPI, hashed-key auth,
  RBAC, tenant isolation, rate limiting, tracing, audit, metrics.
- CLI, seed dataset, hardware detection, Android-edge client.
- Benchmark suite vs naive-RAG baseline with measured results
  (docs/BENCHMARKS.md); 79 tests.
- Deployment: Dockerfile, compose CPU/Postgres/GPU-stub profiles,
  Postgres+pgvector migration, backup/restore scripts, optional k8s,
  CI workflow file (copy to .github/workflows/).
