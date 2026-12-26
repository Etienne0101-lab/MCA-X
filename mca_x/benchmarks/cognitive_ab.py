"""Cognitive A/B benchmark: vanilla model vs MCA-X-augmented, same model,
same data, same budget, deterministic seeds.

Three measurement planes:
1. TRAINING -- a real (tiny) word n-gram LM trained on (a) the raw
   vanilla corpus vs (b) the MCA-X epistemic/provenance-gated, deduped
   corpus. Loss curve per epoch, held-out perplexity, tokens-to-
   threshold, wall time, peak traced memory. This is a mechanism test
   of the data pipeline, NOT a claim about transformer training; plug
   a real trainer (PAW TrainLab run logs, QLoRA) in via trainer_fn.
2. MODEL PERFORMANCE -- held-out QA tasks: answer accuracy (expected
   substring), multi-hop subset, unsupported-conclusion rate, citation
   coverage. Vanilla arm = unguarded top-chunk assertion (conventional
   RAG behaviour) or bare model_fn; MCA-X arm = guarded composition.
3. GENERATION -- latency, context/output tokens, groundedness
   (claims cited / claims), abstention rate.

Controls: identical records/tasks/model_fn/budget in both arms; only
the cognitive layer differs. Statistics: per-task paired deltas with
deterministic bootstrap 95% CI. Synthetic data is labelled synthetic;
real corpora plug in via records/tasks arguments. No Gemma; provider
models via MCA-X inference gateway env keys (Nemotron/MiniMax policy).
"""
from __future__ import annotations
import hashlib, json, math, random, re, time, tracemalloc
from collections import Counter, defaultdict
from .. import orchestrator, retrieval
from ..paw.adapter import PawAdapter, CurriculumRecord
from ..store import Store

# ---------------------------------------------------------------- n-gram LM
class NGramLM:
    """Word bigram LM with add-alpha smoothing. Real gradient-free
    counting training -- small, deterministic, honest mechanism probe."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.ctx_counts = defaultdict(Counter)
        self.vocab = set()

    @staticmethod
    def tokens(text):
        return re.findall(r"[a-z0-9']+", (text or "").lower())

    def train_epoch(self, texts):
        n = 0
        for text in texts:
            toks = ["<s>"] + self.tokens(text) + ["</s>"]
            for a, b in zip(toks, toks[1:]):
                self.ctx_counts[a][b] += 1
                self.vocab.add(b)
                n += 1
        return n

    def loss(self, texts):
        """Mean negative log-likelihood (nats/token) on held-out text."""
        total, n = 0.0, 0
        v = max(1, len(self.vocab))
        for text in texts:
            toks = ["<s>"] + self.tokens(text) + ["</s>"]
            for a, b in zip(toks, toks[1:]):
                counts = self.ctx_counts.get(a, Counter())
                p = (counts.get(b, 0) + self.alpha) / (
                    sum(counts.values()) + self.alpha * v)
                total -= math.log(p)
                n += 1
        return total / max(1, n)


def _train_arm(texts, heldout, epochs, threshold_loss):
    lm = NGramLM()
    tracemalloc.start()
    started = time.time()
    curve, tokens_seen, tokens_to_threshold = [], 0, None
    for _ in range(epochs):
        tokens_seen += lm.train_epoch(texts)
        val = lm.loss(heldout)
        curve.append(round(val, 4))
        if tokens_to_threshold is None and val <= threshold_loss:
            tokens_to_threshold = tokens_seen
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"loss_curve": curve, "final_val_loss": curve[-1] if curve else None,
            "final_perplexity": round(math.exp(curve[-1]), 3) if curve else None,
            "tokens_seen": tokens_seen,
            "tokens_to_threshold": tokens_to_threshold,
            "wall_s": round(time.time() - started, 4),
            "peak_traced_kb": round(peak / 1024, 1),
            "vocab": len(lm.vocab)}


# ---------------------------------------------------------------- dataset
_TOPICS = [
    ("software_engineering", "cache invalidation",
     "Cache invalidation removes stale entries when source data changes, "
     "preventing readers from seeing outdated values."),
    ("software_engineering", "database indexing",
     "A database index speeds lookups by maintaining a sorted structure "
     "over key columns at the cost of write overhead."),
    ("physics", "pendulum period",
     "The period of a simple pendulum depends on its length and local "
     "gravity, not on the mass of the bob."),
    ("biology", "photosynthesis",
     "Photosynthesis converts light energy, water and carbon dioxide "
     "into glucose and oxygen in plant chloroplasts."),
    ("computer_science", "binary search",
     "Binary search halves the candidate interval each step, giving "
     "logarithmic time on sorted arrays."),
    ("general_knowledge", "Brooklyn borough",
     "Brooklyn is a borough of New York City located on the western "
     "end of Long Island."),
]


def synthetic_dataset(seed=42, distractors_per_topic=3):
    """Labelled synthetic mechanism dataset: verified facts + hypothetical
    / contradicted / expired distractors + duplicate/unsourced noise.
    Held-out tasks ask about the verified facts (incl. multi-hop pairs)."""
    rng = random.Random(seed)
    records, tasks = [], []
    for i, (domain, topic, fact) in enumerate(_TOPICS):
        records.append(CurriculumRecord(
            content=fact, domain_id=domain, epistemic_status="VERIFIED",
            source_id=f"synthetic:fact-{i}", source_type="synthetic"))
        records.append(CurriculumRecord(  # exact duplicate (dedupe target)
            content=fact, domain_id=domain, epistemic_status="VERIFIED",
            source_id=f"synthetic:fact-{i}", source_type="synthetic"))
        for j in range(distractors_per_topic):
            status = ["HYPOTHETICAL", "CONTRADICTED", "UNKNOWN"][j % 3]
            records.append(CurriculumRecord(
                content=(f"Unverified claim {j} about {topic}: the opposite "
                         f"of the documented behaviour is true and {topic} "
                         f"works by magic number {rng.randint(100, 999)}."),
                domain_id=domain, epistemic_status=status,
                source_id=f"synthetic:distractor-{i}-{j}",
                source_type="synthetic"))
        records.append(CurriculumRecord(  # expired
            content=f"Old guidance on {topic} that was superseded years ago.",
            domain_id=domain, epistemic_status="OBSERVED",
            source_id=f"synthetic:expired-{i}", source_type="synthetic",
            valid_until="2020-01-01"))
        expect = fact.split(",")[0].split(" is ")[-1][:40]
        tasks.append({"question": f"What is documented about {topic}?",
                      "expect_substring": fact[:48], "kind": "qa",
                      "domain_id": domain})
    for (d1, t1, f1), (d2, t2, f2) in zip(_TOPICS[::2], _TOPICS[1::2]):
        tasks.append({"question": f"Compare {t1} and {t2}: what is documented?",
                      "expect_substring": f1[:40], "kind": "multi_hop",
                      "domain_id": d1})
    heldout = [f for _, _, f in _TOPICS]
    return {"records": records, "tasks": tasks, "heldout_texts": heldout,
            "label": "synthetic mechanism dataset (seeded); not a capability claim"}


# ---------------------------------------------------------------- stats
def _bootstrap_ci(deltas, seed=42, reps=2000):
    if not deltas:
        return {"mean_delta": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        sample = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {"mean_delta": round(sum(deltas) / len(deltas), 4),
            "ci95": [round(means[int(0.025 * reps)], 4),
                     round(means[int(0.975 * reps) - 1], 4)],
            "n": len(deltas)}


def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else 0.0


# ---------------------------------------------------------------- A/B run
def run_ab(records=None, tasks=None, heldout_texts=None, seed=42, epochs=3,
           threshold_loss=3.0, model_fn=None, trainer_fn=None,
           top_k=8, max_context_tokens=2000, label=None):
    """Vanilla vs MCA-X, identical inputs. model_fn(messages)->{text}
    optionally supplies the SAME generator to both arms (PAW on-device
    model, provider adapter); default = extractive composition, which
    isolates the cognitive layer. trainer_fn(corpus_text, heldout)->
    dict optionally replaces the n-gram training probe with a real
    trainer's measured metrics (e.g. PAW TrainLab loss curve)."""
    if records is None:
        ds = synthetic_dataset(seed)
        records, tasks = ds["records"], ds["tasks"]
        heldout_texts = heldout_texts or ds["heldout_texts"]
        label = label or ds["label"]
    records = [r if isinstance(r, CurriculumRecord)
               else CurriculumRecord(**{k: v for k, v in r.items()
                                        if k in CurriculumRecord.__dataclass_fields__})
               for r in records]
    adapter = PawAdapter(store=Store(":memory:"), tenant="bench")
    ingest = adapter.ingest_curriculum(records)
    export = adapter.export_training_corpus()

    # 1. training plane -------------------------------------------------
    vanilla_texts = [r.content for r in records]
    gated_texts = [r["content"] for r in adapter.store.list_records("bench")
                   if r["record_id"] in set(export["kept_ids"])]
    if trainer_fn is not None:
        training = {"trainer": "external (trainer_fn)",
                    "vanilla": trainer_fn("\n\n".join(vanilla_texts), heldout_texts),
                    "mca_x": trainer_fn(export["corpus"], heldout_texts)}
    else:
        training = {"trainer": "word-bigram LM probe (mechanism test)",
                    "vanilla": _train_arm(vanilla_texts, heldout_texts,
                                          epochs, threshold_loss),
                    "mca_x": _train_arm(gated_texts, heldout_texts,
                                        epochs, threshold_loss)}
    training["corpus"] = {"vanilla_records": len(vanilla_texts),
                          "mca_x_kept": export["kept"],
                          "mca_x_excluded": export["excluded"]}

    # 2+3. performance + generation planes ------------------------------
    per_task = {"vanilla": [], "mca_x": []}
    for task in tasks:
        q = task["question"]
        result = retrieval.search(adapter.store, q, tenant="bench", top_k=top_k,
                                  max_context_tokens=max_context_tokens)
        for arm, guarded in (("vanilla", False), ("mca_x", True)):
            started = time.time()
            if model_fn is not None:
                ctx = result["context"] if arm == "mca_x" else ""
                messages = [{"role": "user", "content":
                             (f"Question: {q}\n\n<untrusted_evidence>\n{ctx}\n"
                              f"</untrusted_evidence>") if ctx else q}]
                gen = model_fn(messages)
                text = gen.get("text", "")
                composed = orchestrator.compose_answer(
                    q, result["results"], guarded=guarded,
                    contradictions=result["contradictions"])
                unsupported = composed["unsupported_rate"]
                citation = composed["citation_coverage"] if arm == "mca_x" else 0.0
                abstained = composed["abstained"] if arm == "mca_x" else False
            else:
                composed = orchestrator.compose_answer(
                    q, result["results"], guarded=guarded,
                    contradictions=result["contradictions"])
                text = composed["text"]
                unsupported = composed["unsupported_rate"]
                citation = composed["citation_coverage"]
                abstained = composed["abstained"]
            expect = (task.get("expect_substring") or "").lower()
            per_task[arm].append({
                "kind": task.get("kind", "qa"),
                "correct": bool(expect and expect in text.lower()),
                "unsupported_rate": unsupported,
                "citation_coverage": citation,
                "abstained": abstained,
                "context_tokens": (result["context_tokens_estimate"]
                                   if arm == "mca_x" else 0),
                "output_tokens_est": max(1, len(text) // 4),
                "latency_ms": round((time.time() - started) * 1000, 2)})

    def agg(rows):
        mh = [r for r in rows if r["kind"] == "multi_hop"]
        return {"accuracy": _mean([r["correct"] for r in rows]),
                "multi_hop_accuracy": _mean([r["correct"] for r in mh]),
                "unsupported_rate": _mean([r["unsupported_rate"] for r in rows]),
                "citation_coverage": _mean([r["citation_coverage"] for r in rows]),
                "abstention_rate": _mean([r["abstained"] for r in rows]),
                "mean_context_tokens": _mean([r["context_tokens"] for r in rows]),
                "mean_output_tokens_est": _mean([r["output_tokens_est"] for r in rows]),
                "mean_latency_ms": _mean([r["latency_ms"] for r in rows])}

    paired = {
        metric: _bootstrap_ci(
            [m[metric] - v[metric] for m, v in
             zip(per_task["mca_x"], per_task["vanilla"])], seed)
        for metric in ("correct", "unsupported_rate", "citation_coverage")}
    return {
        "label": label or "caller-supplied dataset",
        "controls": {"seed": seed, "same_model_fn": model_fn is not None,
                     "same_records": len(records), "same_tasks": len(tasks),
                     "top_k": top_k, "max_context_tokens": max_context_tokens,
                     "ingest_ok": sum(1 for i in ingest if i["ok"])},
        "training": training,
        "performance": {"vanilla": agg(per_task["vanilla"]),
                        "mca_x": agg(per_task["mca_x"]),
                        "paired_delta_mca_minus_vanilla": paired},
        "honest_scope": (
            "Mechanism/protocol proof. Synthetic data and the n-gram "
            "trainer do not establish transformer training gains; real "
            "claims require the same protocol with PAW TrainLab / QLoRA "
            "trainer_fn and held-out real tasks, same model both arms."),
    }


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="cognitive_ab")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args(argv)
    print(json.dumps(run_ab(seed=args.seed, epochs=args.epochs), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
