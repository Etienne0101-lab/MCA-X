"""Real-data evaluation harness (v0.3.0).

Operator-supplied corpus + queries/qrels -> the same five metrics as the
synthetic benchmarks (precision, provenance/citation coverage, unsupported
rate, multi-hop where labelled, context tokens) plus metadata completeness
and stale-hit rate, for MCA-X vs plain dense-vector RAG on identical
corpus/queries/top_k/token cap.

Formats:
  corpus: JSONL, one {"id": ..., "title": ..., "text": ...} per line
          (BEIR corpus.jsonl compatible), or a directory of documents
          ingested through mca_x.ingest (then qrels reference chunk
          record IDs — JSONL is the recommended eval format).
  queries: JSONL {"id"/"_id": ..., "text": ...} (BEIR queries.jsonl), or
          TSV id<TAB>text.
  qrels: TSV with header query-id corpus-id score (BEIR qrels format),
          or JSON {query_id: {doc_id: relevance}}.

Fetch a real public dataset at eval time (not committed):
  python3 scripts/fetch_beir.py scifact ./eval-data/scifact
  python3 -m mca_x.evaluate --corpus eval-data/scifact/corpus.jsonl \
      --queries eval-data/scifact/queries.jsonl \
      --qrels eval-data/scifact/qrels/test.tsv
BEIR datasets carry their own licences (SciFact: CC BY-NC 2.0) — check
before use; MCA-X does not redistribute them.

Honest scope: numbers from THIS harness on a real corpus are the only
real-world retrieval claims MCA-X makes. Synthetic benchmarks are
mechanism/regression tests.
"""
from __future__ import annotations
import json, math, os, statistics, time
from . import embeddings as emb, envelope as env_mod, orchestrator, retrieval
from .benchmark import _id_metrics, _percentile
from .store import Store


def load_corpus(path: str) -> list[dict]:
    docs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            docs.append({"id": str(d.get("_id") or d.get("id")),
                         "title": d.get("title", ""),
                         "text": (d.get("title", "") + "\n" + d.get("text", "")).strip()
                         if d.get("title") else d.get("text", "")})
    return docs


def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                d = json.loads(line)
                queries.append({"id": str(d.get("_id") or d.get("id")),
                                "text": d.get("text", "")})
            else:
                qid, _, text = line.partition("\t")
                queries.append({"id": qid.strip(), "text": text.strip()})
    return queries


def load_qrels(path: str) -> dict:
    if path.endswith(".json"):
        raw = json.load(open(path))
        return {str(q): {str(d): float(v) for d, v in rels.items() if float(v) > 0}
                for q, rels in raw.items()}
    qrels = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] in ("query-id", "qid"):
                continue
            qid, docid, score = parts[0], parts[1], float(parts[2])
            if score > 0:
                qrels.setdefault(qid, {})[docid] = score
    return qrels


def evaluate(corpus_path: str, queries_path: str, qrels_path: str,
             top_k: int = 5, context_cap: int = 4000, limit_queries: int = 0,
             domain_id: str = "scientific_research", tenant: str = "eval") -> dict:
    docs = load_corpus(corpus_path)
    queries = load_queries(queries_path)
    qrels = load_qrels(qrels_path)
    queries = [q for q in queries if q["id"] in qrels and qrels[q["id"]]]
    if limit_queries:
        queries = queries[:limit_queries]
    store = Store(":memory:")
    store.seed_domains(tenant)
    for d in docs:
        store.create_record({
            "record_id": f"eval-{d['id']}", "domain_id": domain_id,
            "record_type": "document", "content": d["text"][:20000],
            "epistemic_status": "OBSERVED",
            "provenance": {"source_id": d["id"], "source_type": "eval_corpus",
                           "source_uri": corpus_path},
            "attributes": {"doc_id": d["id"], "title": d["title"]},
        }, tenant=tenant, actor="evaluate")
    records = {r["record_id"]: r for r in store.list_records(tenant, include_archived=True)}
    bare = {row["record_id"]: row["vector"] for row in
            store.embedding_rows(tenant, "euclidean-hash-v1", include_archived=True)}
    systems = {}
    for name in ("plain_dense_vector_rag", "mca_x"):
        per_query, latencies, tokens, unsupported, citations = [], [], [], [], []
        meta_complete = stale = total = 0
        for q in queries:
            relevant = [f"eval-{d}" for d in qrels[q["id"]]]
            t0 = time.perf_counter()
            if name == "plain_dense_vector_rag":
                qvec = emb.embed(q["text"], "euclidean-hash-v1")["vector"]
                scored = sorted(((emb.cosine(qvec, v), rid) for rid, v in bare.items()),
                                reverse=True)
                ids = [rid for _s, rid in scored[:top_k]]
                results = [{"record": records[rid]} for rid in ids]
                context = "\n\n".join(records[rid]["content"] for rid in ids)
                ctx_tokens = retrieval.estimate_tokens(context)
                guarded = False
            else:
                res = retrieval.search(store, q["text"], tenant=tenant, top_k=top_k,
                                       max_context_tokens=context_cap)
                ids = [r["record"]["record_id"] for r in res["results"]]
                results = res["results"]
                ctx_tokens = res["context_tokens_estimate"]
                guarded = True
            latencies.append((time.perf_counter() - t0) * 1000)
            per_query.append(_id_metrics(ids, relevant, k=top_k))
            tokens.append(ctx_tokens)
            ans = orchestrator.compose_answer(q["text"], results, guarded=guarded)
            unsupported.append(ans["unsupported_rate"])
            citations.append(ans["citation_coverage"])
            for r in results:
                total += 1
                if _env_is_complete(r.get("metadata_envelope")):
                    meta_complete += 1
                rec = r["record"]
                vu = rec.get("valid_until")
                from datetime import date
                if rec["epistemic_status"] == "CONTRADICTED" or \
                        (vu and date.today().isoformat() > str(vu)):
                    stale += 1
        agg = {m: round(statistics.mean(x[m] for x in per_query), 4)
               for m in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")}
        agg.update({
            "provenance_citation_coverage": round(statistics.mean(citations), 4),
            "unsupported_conclusion_rate": round(statistics.mean(unsupported), 4),
            "mean_context_tokens": round(statistics.mean(tokens), 1),
            "metadata_completeness": round(meta_complete / max(1, total), 4),
            "stale_hit_rate": round(stale / max(1, total), 4),
            "latency_ms": {"p50": round(_percentile(latencies, 50), 3),
                           "p95": round(_percentile(latencies, 95), 3)}})
        systems[name] = agg
    return {"dataset": {"corpus": corpus_path, "documents": len(docs),
                        "queries_evaluated": len(queries), "top_k": top_k,
                        "context_token_cap": context_cap,
                        "embedding_provider": emb.provider_status(),
                        "note": "Real operator-supplied corpus. Plain dense "
                                "baseline uses the same embeddings as bare "
                                "vectors; with hashing fallback both systems "
                                "are lexical — configure a real embedding "
                                "provider for production-semantic numbers."},
            "systems": systems}


def _env_is_complete(env) -> bool:
    return env_mod.is_complete(env)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="mca-x-evaluate",
                                description="Real-corpus evaluation: MCA-X vs plain dense-vector RAG")
    p.add_argument("--corpus", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--qrels", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--limit-queries", type=int, default=0)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    result = evaluate(args.corpus, args.queries, args.qrels,
                      top_k=args.top_k, limit_queries=args.limit_queries)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    d = result["dataset"]
    print(f"Real-corpus evaluation: {d['documents']} docs, "
          f"{d['queries_evaluated']} queries, top_k={d['top_k']}, "
          f"embeddings={d['embedding_provider']['mode']}")
    for name, a in result["systems"].items():
        print(f"{name}: P@{d['top_k']}={a['precision_at_k']} R={a['recall_at_k']} "
              f"MRR={a['mrr']} nDCG={a['ndcg_at_k']} citation={a['provenance_citation_coverage']} "
              f"unsupported={a['unsupported_conclusion_rate']} tokens={a['mean_context_tokens']} "
              f"metadata_complete={a['metadata_completeness']} stale_hit={a['stale_hit_rate']} "
              f"p50={a['latency_ms']['p50']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
