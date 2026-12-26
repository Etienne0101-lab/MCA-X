# MCA-X x PAW integration (v0.16.0)

Stephen's commission (2026-12-26): integrate MCA-X with the PAW platform
(https://github.com/Etienne0101-lab/PAW) so models can be trained using
this architecture on PAW, with capacity to measure/benchmark training,
model performance and generation against vanilla models without the
cognitive architecture.

## PAW audit (verified from repo, 2026-12-26)

- **Runtime:** native Kotlin Android (Compose/Material 3), single module,
  built for Galaxy S24 FE (Exynos 2400e, 8 GB). llama.cpp pinned b5740 via
  NDK/JNI, GGUF models, CPU-only, one resident model, sequential agents.
- **Training:** TrainLab + native ggml AdamW (`llama_opt_init/epoch`).
  Norms-only works on any GGUF (norm tensors are F32); last-layers/full
  needs an F32 base (SmolLM2-360M F32 catalog entry; 3B F32 ~12 GB does
  not fit the phone and PAW refuses). Corpus = Knowledge base / chat /
  pasted text, ctx 256, 95/5 split, per-epoch loss reported, run logged
  to KB. Recipes: NORMS / SFT_LAST4 / DISTILL_FULL / PRETRAIN_CONT.
  ChatML SFT formatting; Q/A pair parsing from teacher generation.
- **Knowledge:** local RAG, 900-char chunks, 384-dim hashing vectors,
  cosine retrieval, `contextBlock()` citation prompt. Lexical, labelled.
- **Curriculum/auto-improve (AEI):** 12-domain curriculum with mastery
  tracking, generated environments, user-armed 15-min gated checks,
  candidate-only training, user-approved promotion (>=2% held-out
  valLoss), rollback + audit. Qwen2.5-Coder-3B primary (Qwen Research
  License, non-commercial; "Built with Qwen"); PAW itself MIT.
- **API:** localhost-only OpenAI-compatible (`/v1/chat/completions`,
  `/v1/models`, `/health`), optional bearer token, SSE, measured
  tokens/sec + TTFT. Cloud provider router (OpenRouter) optional.
- **Extension points used:** Knowledge context assembly, TrainLab corpus
  source, Distill Q/A pairs, auto-improve promotion gate, localhost API.

## Architecture

```
PAW (phone, Kotlin)                         MCA-X (server or embedded)
  llama.cpp GGUF model                        typed memory + envelopes
  TrainLab (norms/F32 AdamW)  --corpus---->   epistemic/provenance gate
  Knowledge RAG (hashing)     <-evidence---   domain-gated retrieval
  Chat/Agents                 <-claims-----   unsupported-conclusion guard
  Auto-improve gate           <-verdict----   cognitive A/B harness
        |  localhost OpenAI API                    |  REST /api/v1/*
        +---- PawModelClient (MCA-X side)          +---- McaXClient (PAW side)
```

MCA-X does **not** train weights and does not retrofit architecture into
a pretrained transformer. It is the cognitive layer around PAW training
and generation: what data is allowed to train, what evidence grounds a
generation, what may be asserted, and whether any of it measurably helps.

## What shipped in MCA-X (additive, no PAW push)

- `mca_x/paw/adapter.py` — `PawAdapter` (embedded mode):
  `ingest_curriculum` / `ingest_qa_pairs` (epistemic + provenance
  metadata, domain validators reject invalid states pre-commit),
  `context_bundle` (cited, flagged evidence replacing/augmenting
  `Knowledge.contextBlock`), `grounded_generate` (PAW model via
  `model_fn`, or MCA-X gateway Nemotron/MiniMax env keys; guard verdict
  attached; generations stored INFERRED, never auto-VERIFIED),
  `export_training_corpus` (TrainLab corpus + ChatML SFT; gate below),
  `record_training_run` (loss curves into auditable memory),
  `PAW_KOTLIN_SNIPPET` (prepared PAW-side `McaX.kt`, Stephen applies).
- `mca_x/paw/client.py` — `McaXClient` (PAW/phone -> deployed MCA-X
  REST, key from env) and `PawModelClient` (MCA-X -> PAW localhost API).
  No Gemma, refused client-side.
- `mca_x/benchmarks/cognitive_ab.py` — A/B harness (below).

**Training-data gate (the architectural difference):** only
VERIFIED/OBSERVED records with source provenance train by default;
INFERRED opt-in and labelled; HYPOTHETICAL/CONTRADICTED/UNKNOWN/expired/
unsourced/duplicates excluded and counted, never silently dropped.

## Benchmark protocol (vanilla vs MCA-X, same model)

`python3 -m mca_x.benchmarks.cognitive_ab` (mechanism run) or
`run_ab(records, tasks, heldout_texts, model_fn=..., trainer_fn=...)`.

Controls: identical records, tasks, model, top-k and token budget in
both arms; deterministic seed; only the cognitive layer differs.
Vanilla arm = raw corpus + unguarded top-chunk assertion (conventional
RAG behaviour) or bare model. MCA-X arm = gated corpus + guarded,
cited composition / evidence-fenced generation.

Three planes:
1. **Training:** loss curve, held-out perplexity, tokens-to-threshold,
   wall time, peak memory. Local probe = real word-bigram LM training
   (mechanism test of the data pipeline). Real claims: pass
   `trainer_fn(corpus, heldout)` wrapping PAW TrainLab runs or QLoRA,
   same base model/recipe/epochs both arms, report valLoss deltas.
2. **Model performance:** held-out QA accuracy, multi-hop subset,
   unsupported-conclusion rate, citation coverage, abstention.
3. **Generation:** latency, context/output tokens, groundedness.
   Statistics: per-task paired deltas, deterministic bootstrap 95% CI.

Mechanism run (synthetic seeded dataset, 36 records / 9 tasks, labelled
synthetic — protocol proof, not a capability claim): gated corpus kept
6/36 records (6 duplicates, 18 hypothetical/contradicted/unknown,
6 expired excluded); n-gram probe trained on 315 vs 2,049 tokens to
held-out loss 1.465 vs 1.552 (perplexity 4.33 vs 4.72); unsupported
rate 0.000 vs 0.667; citation coverage 0.778 vs 0.000; accuracy equal
(0.556 both, extractive composition isolates the cognitive layer).

## Setup for Stephen

1. Deploy MCA-X (docs/DEPLOYMENT.md) or run embedded on desktop/CI.
2. PAW side: apply `PAW_KOTLIN_SNIPPET` as `core/McaX.kt`, set base URL
   + API key (Keystore-backed settings), hook `reasoningQuery` into
   Chat/Agent context assembly. **Not pushed to PAW — your one-line go
   per repo.**
3. Training: export gated corpus server-side
   (`PawAdapter.export_training_corpus`) -> import as TrainLab corpus
   source "MCA-X gated"; log runs back via `record_training_run`.
4. Benchmark before promotion: run the A/B with the same PAW model in
   both arms (`PawModelClient.chat` as `model_fn` where reachable —
   PAW API is localhost-only, so on-phone/Termux/tunnel), and feed the
   verdict into PAW's existing user-approved promotion gate.

## Honest limits

- No on-device MCA-X runtime yet: phone talks REST to a deployed MCA-X;
  embedded mode is Python (server/desktop). Android edge client module
  exists (docs/ANDROID_EDGE.md); full on-device fabric is future work.
- N-gram trainer and synthetic tasks prove the protocol, not transformer
  gains. Real numbers need PAW TrainLab/QLoRA runs + held-out real
  tasks on Stephen's device/keys.
- Qwen2.5-Coder-3B licence: non-commercial research; AEI/PAW training
  with it stays non-commercial. No Gemma anywhere.
- Peak preservation: additive package only; codec/server paths untouched.
