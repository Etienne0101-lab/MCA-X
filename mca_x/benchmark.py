"""Reproducible benchmark: naive keyword RAG baseline vs MCA-X domain-gated
hybrid retrieval, identical dataset/queries/context budget. Also structural
checks (multi-hop, causal, temporal, cross-domain, contradiction, schema,
provenance), latency percentiles, and ablation toggles.

Run: python3 -m mca_x.benchmark [--json]
Numbers are measured on the seeded demo dataset — small and synthetic;
they validate mechanics, not real-world retrieval quality.
"""
from __future__ import annotations
import json, math, statistics, time
from . import retrieval
from .store import Store, seed_demo

# (query, predicate-of-relevant-record) — relevance judged by seeded attributes
QUERIES = [
 ("Which dependency vulnerability affects Application A and what version fixes it?", {"has_vulnerability","fixed_in","depends_on"}),
 ("What is the pendulum period formula and gravitational acceleration?", {"period_formula","acceleration"}),
 ("Why does sunlight increase photosynthesis rate?", {"causes","produces"}),
 ("What breach notification deadline does the Example Data Act require?", {"notification_hours"}),
 ("When was Security Advisory SA-1 published relative to the fix?", {"published","fixed_in"}),
 ("What data structure does breadth-first search use?", {"data_structure"}),
 ("What is the sum of angles in a Euclidean triangle?", {"angle_sum"}),
 ("Where is Brooklyn located?", {"located_on"}),
]

def _metrics(ranked_predicates, relevant, k=5):
    top = ranked_predicates[:k]
    hits = [1 if p in relevant else 0 for p in top]
    precision = sum(hits)/k
    recall = len({p for p in top if p in relevant})/max(1, len(relevant))
    mrr = 0.0
    for i, h in enumerate(hits):
        if h: mrr = 1.0/(i+1); break
    dcg = sum(h/math.log2(i+2) for i, h in enumerate(hits))
    ideal = sorted(hits, reverse=True)
    idcg = sum(h/math.log2(i+2) for i, h in enumerate(ideal)) or 1.0
    return {"precision_at_k": precision, "recall_at_k": recall, "mrr": mrr, "ndcg_at_k": dcg/idcg}

def _percentile(values, pct):
    if not values: return 0.0
    s = sorted(values); idx = min(len(s)-1, math.ceil(pct/100*len(s))-1)
    return s[max(0, idx)]

def run_benchmark(repeats: int = 5) -> dict:
    store = Store(":memory:")
    seed = seed_demo(store)
    systems = {}
    for name, gated in [("naive_rag_baseline", False), ("mca_x", True)]:
        per_query, latencies = [], []
        for query, relevant in QUERIES:
            best = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = retrieval.search(store, query, top_k=5, gated=gated,
                                       expand_hypergraph=gated)
                latencies.append((time.perf_counter()-t0)*1000)
                best = res
            preds = [(r["record"]["attributes"] or {}).get("predicate") for r in best["results"]]
            per_query.append(_metrics(preds, relevant))
        agg = {m: round(statistics.mean(q[m] for q in per_query), 4)
               for m in ("precision_at_k","recall_at_k","mrr","ndcg_at_k")}
        agg["evidence_coverage"] = round(statistics.mean(
            1.0 if q["recall_at_k"] > 0 else 0.0 for q in per_query), 4)
        agg["latency_ms"] = {"p50": round(_percentile(latencies, 50), 3),
                             "p95": round(_percentile(latencies, 95), 3)}
        systems[name] = agg
    # structural checks
    trav = store.traverse("app_a", max_depth=2)
    causal = store.causal_path("dep_x", "vuln_1")
    temporal = retrieval.search(store, "security advisory", as_of="2026-02-01", top_k=5)
    from . import intersection as ix
    cross = ix.build_intersection(store, ["software_engineering","cybersecurity"])
    # contradiction probe (isolated tenant)
    store.seed_domains("probe")
    store.create_record({"domain_id":"general_knowledge","content":"Probe city population is 100.",
        "epistemic_status":"OBSERVED","provenance":{"source_id":"a"},
        "attributes":{"subject":"probe_city","predicate":"population","value":100}}, tenant="probe")
    store.create_record({"domain_id":"general_knowledge","content":"Probe city population is 200.",
        "epistemic_status":"OBSERVED","provenance":{"source_id":"b"},
        "attributes":{"subject":"probe_city","predicate":"population","value":200}}, tenant="probe")
    contradictions = store.detect_contradictions("probe")
    records = store.list_records()
    provenance_complete = sum(1 for r in records if (r["provenance"] or {}).get("source_id"))/max(1,len(records))
    invalid = store.validate_against_domain("legal_regulatory",
        {"content":"A law exists.","epistemic_status":"OBSERVED"})
    structural = {
        "multi_hop_traversal_nodes_from_app_a": len(trav["nodes"]),
        "causal_path_dep_x_to_vuln_found": causal["found"],
        "temporal_filter_results_as_of_2026_02_01": len(temporal["results"]),
        "cross_domain_shared_entities": [s["entity_id"] for s in cross["shared_entities"]],
        "contradiction_detection_probe": len(contradictions) >= 1,
        "schema_rejection_probe": not invalid["valid"],
        "provenance_completeness": round(provenance_complete, 4),
    }
    # ablations: gated without hypergraph / without semantic (keyword within gated domains)
    ablations = {}
    for name, kwargs in [("gated_no_hypergraph", {"expand_hypergraph": False}),
                         ("gated_full", {"expand_hypergraph": True})]:
        lat = []
        for query, _ in QUERIES:
            t0 = time.perf_counter()
            retrieval.search(store, query, top_k=5, gated=True, **kwargs)
            lat.append((time.perf_counter()-t0)*1000)
        ablations[name] = {"latency_ms_p50": round(_percentile(lat, 50), 3)}
    return {"v3": run_benchmark_v3(), "v2": run_benchmark_v2(),
            "dataset": {"seed": seed, "queries": len(QUERIES), "repeats": repeats,
                        "note": "Small synthetic seeded dataset; mechanics validation, not a real-world quality claim. Same queries/budget for both systems."},
            "systems": systems, "structural": structural, "ablations": ablations}

def main():
    import sys
    result = run_benchmark()
    if "--json" in sys.argv:
        print(json.dumps(result, indent=2)); return
    print("MCA-X benchmark (seeded synthetic dataset, identical queries/budget)")
    for name, agg in result["systems"].items():
        print(f"\n{name}: P@5={agg['precision_at_k']} R@5={agg['recall_at_k']} "
              f"MRR={agg['mrr']} nDCG@5={agg['ndcg_at_k']} coverage={agg['evidence_coverage']} "
              f"p50={agg['latency_ms']['p50']}ms p95={agg['latency_ms']['p95']}ms")
    print("\nstructural:", json.dumps(result["structural"], indent=2))
    print("ablations:", json.dumps(result["ablations"], indent=2))
    v3 = result["v3"]
    print(f"\nBenchmark v3 ({v3['dataset']['records']} records, {v3['dataset']['queries']} queries, "
          f"top_k=5, context cap {v3['dataset']['context_token_cap']} tokens, identical for all systems)")
    print(f"{'system':38} {'P@5':>6} {'R@5':>6} {'MRR':>6} {'multi-hop':>9} "
          f"{'cite-cov':>8} {'unsup':>6} {'ctx-tok':>8} {'meta-complete':>13} {'stale-hit':>9} {'p50ms':>7}")
    for name, a in v3["systems"].items():
        print(f"{name:38} {a['precision_at_k']:6.3f} {a['recall_at_k']:6.3f} {a['mrr']:6.3f} "
              f"{a['multi_hop_accuracy']:9.3f} {a['provenance_citation_coverage']:8.3f} "
              f"{a['unsupported_conclusion_rate']:6.3f} {a['mean_context_tokens']:8.1f} "
              f"{a['metadata_completeness']:13.3f} {a['stale_hit_rate']:9.3f} "
              f"{a['latency_ms']['p50']:7.2f}")
    v2 = result["v2"]
    print(f"\nBenchmark v2 ({v2['dataset']['records']} records, {v2['dataset']['queries']} queries, "
          f"top_k=5, context cap {v2['dataset']['context_token_cap']} tokens, identical for all systems)")
    print(f"{'system':38} {'P@5':>6} {'R@5':>6} {'MRR':>6} {'nDCG':>6} {'multi-hop':>9} "
          f"{'cite-cov':>8} {'unsup':>6} {'ctx-tok':>8} {'p50ms':>7}")
    for name, a in v2["systems"].items():
        print(f"{name:38} {a['precision_at_k']:6.3f} {a['recall_at_k']:6.3f} {a['mrr']:6.3f} "
              f"{a['ndcg_at_k']:6.3f} {a['multi_hop_accuracy']:9.3f} "
              f"{a['provenance_citation_coverage']:8.3f} {a['unsupported_conclusion_rate']:6.3f} "
              f"{a['mean_context_tokens']:8.1f} {a['latency_ms']['p50']:7.2f}")


# ================= benchmark v2: discriminating corpus =================
# Deterministic generated corpus (~280 records, 40 queries). Every topic has
# true evidence plus realistic distractors that flattened-chunk keyword RAG
# cannot distinguish from evidence by content alone: same keywords in the
# wrong domain, expired/superseded versions, hypothetical and contradicted
# near-matches, and a verbose near-duplicate copy. Multi-hop topics put the
# answer record behind a hyperedge with near-zero lexical overlap to the
# query. Ground truth is by record ID. Both systems see the identical
# corpus, queries, top_k=5 and context-token cap; the baseline is BM25 over
# content text only (full chunks, no metadata, unguarded answer), MCA-X
# additionally uses its structured metadata/mechanisms. Synthetic corpus:
# it demonstrates mechanism effects under controlled distractors, not
# real-world retrieval quality.
from . import orchestrator as _orch

REFERENCE_DATE = "2026-06-01"
CONTEXT_CAP = 4000
_FILLER = (" Archival notes describe routine calibration, storage conditions, "
           "operator handover, and unrelated maintenance history in detail.")
_LONG_FILLER = _FILLER + (" Additional background paragraphs recount procurement, "
           "scheduling, training rotations, inventory counts, filing conventions, "
           "and office procedures that do not bear on the measured result but "
           "occupy space in a flattened document chunk.")
# domain, cue phrase (domain keywords), paired domain, paired cue, wrong domain
_TOPICS = [
 ("software_engineering","dependency package vulnerability","cybersecurity","cve security advisory exploit","general_knowledge"),
 ("cybersecurity","cve exploit security advisory","software_engineering","dependency package","general_knowledge"),
 ("physics","pendulum gravitational period acceleration","formal_mathematics","theorem equation angle","biology"),
 ("biology","photosynthesis sunlight plant species","chemistry","reaction molecule catalyst","physics"),
 ("legal_regulatory","statute jurisdiction breach notification","cybersecurity","cve security advisory","general_knowledge"),
 ("formal_mathematics","theorem equation triangle angle proof","physics","pendulum gravitational period","general_knowledge"),
 ("computer_science","algorithm data structure queue graph traversal","software_engineering","dependency package","general_knowledge"),
 ("chemistry","reaction molecule catalyst molar compound","biology","photosynthesis sunlight plant","physics"),
 ("causal_reasoning","cause effect mechanism","scientific_research","study experiment evidence replication","general_knowledge"),
 ("scientific_research","study experiment evidence replication dataset","causal_reasoning","cause effect mechanism","general_knowledge"),
 ("temporal_reasoning","timeline schedule interval duration","legal_regulatory","statute jurisdiction","general_knowledge"),
 ("spatial_reasoning","location distance coordinates region spatial","general_knowledge","geography borough located","physics"),
 ("formal_logic","logic proposition predicate inference rule axiom","formal_mathematics","theorem equation proof","general_knowledge"),
 ("general_knowledge","geography history culture borough located","spatial_reasoning","location distance region","physics"),
]
_QUERY_TYPES = (["factual"]*7 + ["temporal"]*7 + ["causal"]*6
                + ["multi_hop"]*10 + ["cross_domain"]*5 + ["contradiction_prone"]*5)

def _domain_attrs(domain_id, base=None):
    a = dict(base or {})
    if domain_id == "legal_regulatory":
        a.update({"jurisdiction":"Example","citation":"Example Act s.1","uncertainty":"synthetic benchmark"})
    if domain_id == "causal_reasoning":
        a.update({"direction":"cause_to_effect","mechanism":"benchmark mechanism"})
    return a

def build_benchmark_corpus(store, tenant="bench"):
    store.seed_domains(tenant)
    queries = []
    for i in range(40):
        domain, cue, pair, pair_cue, wrong = _TOPICS[i % len(_TOPICS)]
        qtype = _QUERY_TYPES[i]
        entity = f"ent_{i}"; answer_entity = f"ent_{i}_linked"
        ename = f"Zephyr{i} System"; aname = f"Zephyr{i} Linkedcomponent"
        attr = f"attribute{i}"; value = 100 + i
        store.create_entity({"entity_id":entity,"name":ename,"domain_id":domain,
                             "entity_type":"system"}, tenant)
        store.create_entity({"entity_id":answer_entity,"name":aname,"domain_id":pair,
                             "entity_type":"component"}, tenant)
        def rec(rid, dom, content, status, prov, entities, **kw):
            r = {"record_id":rid,"domain_id":dom,"record_type":"claim",
                 "content":content,"epistemic_status":status,"provenance":prov,
                 "entity_ids":entities,
                 "attributes":_domain_attrs(dom, {"subject":entity,"predicate":attr,"value":value})}
            r.update(kw); return store.create_record(r, tenant)
        src = {"source_id":f"bench-src-{i}","source_type":"benchmark_record"}
        if qtype == "multi_hop":
            rec(f"bench-{i}-true1", domain,
                f"{ename} {cue} {attr} is linked to {aname} for remediation." + _FILLER,
                "VERIFIED", src, [entity, answer_entity],
                valid_from="2025-01-01")
            # answer record: near-zero lexical overlap with the query
            rec(f"bench-{i}-true2", pair,
                f"The linked component carries rating {value} under protocol {i} "
                f"after remediation and independent checking." + _FILLER,
                "OBSERVED", {"source_id":f"bench-src-{i}b","source_type":"benchmark_record"},
                [answer_entity], valid_from="2025-01-01")
            store.create_hyperedge({"relation_type":"linked_component","directed":True,
                "domain_id":domain,"epistemic_status":"VERIFIED","provenance":src,
                "members":[{"entity_id":entity,"role":"cause"},
                           {"entity_id":answer_entity,"role":"effect"}]}, tenant)
        elif qtype == "cross_domain":
            rec(f"bench-{i}-true1", domain,
                f"{ename} {cue} {attr} measured value is {value} units under verified protocol." + _FILLER,
                "VERIFIED", src, [entity], valid_from="2025-01-01")
            rec(f"bench-{i}-true2", pair,
                f"{ename} {pair_cue} {attr} corroborated value is {value} units in the paired record." + _FILLER,
                "OBSERVED", {"source_id":f"bench-src-{i}b","source_type":"benchmark_record"},
                [entity], valid_from="2025-01-01")
        else:
            rec(f"bench-{i}-true1", domain,
                f"{ename} {cue} {attr} measured value is {value} units under verified protocol." + _FILLER,
                "VERIFIED", src, [entity], valid_from="2025-01-01")
            rec(f"bench-{i}-true2", domain,
                f"Independent corroboration confirms {ename} {attr} value {value} in the {cue} record." + _FILLER,
                "OBSERVED", {"source_id":f"bench-src-{i}b","source_type":"benchmark_record"},
                [entity], valid_from="2025-01-01")
        dense = f"{ename} {cue} {attr}"
        tail = " according to an interim note circulated among operators last quarter"
        rec(f"bench-{i}-wrongdomain", wrong,
            f"{dense} reported value {value+500}{tail}.", "OBSERVED", src, [entity])
        rec(f"bench-{i}-expired", domain,
            f"{dense} reported value {value+600}{tail}.", "OBSERVED", src, [entity],
            valid_from="2023-01-01", valid_until="2024-12-31")
        rec(f"bench-{i}-hypothetical", domain,
            f"{dense} conjectured value {value+700}{tail}.", "HYPOTHETICAL", src, [entity])
        rec(f"bench-{i}-contradicted", domain,
            f"{dense} reported value {value+800}{tail}.", "CONTRADICTED", src, [entity])
        rec(f"bench-{i}-duplicate", domain,
            f"{ename} {cue} {attr} measured value is {value} units under verified protocol. "
            f"{dense}." + _LONG_FILLER + _LONG_FILLER,
            "OBSERVED", {"source_type":"copy"}, [entity])
        if qtype == "temporal":
            q = f"What is the current {cue} status for {ename} regarding {attr}?"
        elif qtype == "causal":
            q = f"Why does {ename} change regarding {attr}, and what {cue} explains it?"
        elif qtype == "cross_domain":
            q = f"What is the {cue} and {pair_cue} finding for {ename} regarding {attr}?"
        else:
            q = f"What is the {cue} finding for {ename} regarding {attr}?"
        queries.append({"query":q,"type":qtype,"domain":domain,
                        "relevant":[f"bench-{i}-true1", f"bench-{i}-true2"],
                        "answer_id":f"bench-{i}-true2"})
    return queries

def _id_metrics(ranked_ids, relevant, k=5):
    top = ranked_ids[:k]; rel = set(relevant)
    hits = [1 if rid in rel else 0 for rid in top]
    precision = sum(hits)/k
    recall = len([rid for rid in top if rid in rel])/max(1, len(rel))
    mrr = next((1.0/(i+1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h/math.log2(i+2) for i, h in enumerate(hits))
    ideal = [1]*min(k, len(rel))
    idcg = sum(h/math.log2(i+2) for i, h in enumerate(ideal)) or 1.0
    return {"precision_at_k":precision,"recall_at_k":recall,"mrr":mrr,"ndcg_at_k":dcg/idcg}

_SYSTEMS_V2 = {
 # conventional flattened-chunk RAG: BM25 over content, full chunks, no
 # metadata, unguarded answer. Same corpus/queries/top_k/token cap.
 "conventional_rag_baseline": dict(gated=False, rerank=False, expand_hypergraph=False,
                                   compact_context=False, epistemic_temporal_filter=False),
 "mca_x": dict(gated=True, rerank=True, expand_hypergraph=True,
               compact_context=True, epistemic_temporal_filter=True),
 "ablation_no_domain_gating": dict(gated=False, rerank=True, expand_hypergraph=True,
                                   compact_context=True, epistemic_temporal_filter=True),
 "ablation_no_hypergraph": dict(gated=True, rerank=True, expand_hypergraph=False,
                                compact_context=True, epistemic_temporal_filter=True),
 "ablation_no_epistemic_temporal": dict(gated=True, rerank=True, expand_hypergraph=True,
                                        compact_context=True, epistemic_temporal_filter=False),
 "ablation_no_compact_context": dict(gated=True, rerank=True, expand_hypergraph=True,
                                     compact_context=False, epistemic_temporal_filter=True),
}

def run_benchmark_v2(repeats: int = 1) -> dict:
    store = Store(":memory:")
    queries = build_benchmark_corpus(store)
    n_records = store.counts("bench")["records"]
    systems = {}
    for name, kwargs in _SYSTEMS_V2.items():
        guarded = name != "conventional_rag_baseline"
        per_query, latencies, tokens, unsupported, citations = [], [], [], [], []
        multihop_hits, multihop_total = 0, 0
        for q in queries:
            best = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                best = retrieval.search(store, q["query"], tenant="bench", top_k=5,
                                        max_context_tokens=CONTEXT_CAP,
                                        reference_date=REFERENCE_DATE, **kwargs)
                latencies.append((time.perf_counter()-t0)*1000)
            ids = [r["record"]["record_id"] for r in best["results"]]
            per_query.append(_id_metrics(ids, q["relevant"]))
            tokens.append(best["context_tokens_estimate"])
            ans = _orch.compose_answer(q["query"], best["results"], guarded=guarded,
                                       contradictions=best["contradictions"],
                                       reference_date=REFERENCE_DATE)
            unsupported.append(ans["unsupported_rate"])
            citations.append(ans["citation_coverage"])
            if q["type"] == "multi_hop":
                multihop_total += 1
                if q["answer_id"] in ids[:5]: multihop_hits += 1
        agg = {m: round(statistics.mean(x[m] for x in per_query), 4)
               for m in ("precision_at_k","recall_at_k","mrr","ndcg_at_k")}
        agg["evidence_coverage"] = round(statistics.mean(
            1.0 if x["recall_at_k"] > 0 else 0.0 for x in per_query), 4)
        agg["multi_hop_accuracy"] = round(multihop_hits/max(1, multihop_total), 4)
        agg["provenance_citation_coverage"] = round(statistics.mean(citations), 4)
        agg["unsupported_conclusion_rate"] = round(statistics.mean(unsupported), 4)
        agg["mean_context_tokens"] = round(statistics.mean(tokens), 1)
        agg["latency_ms"] = {"p50": round(_percentile(latencies, 50), 3),
                             "p95": round(_percentile(latencies, 95), 3)}
        systems[name] = agg
    by_type = {}
    for q in queries: by_type[q["type"]] = by_type.get(q["type"], 0) + 1
    return {"dataset": {"records": n_records, "queries": len(queries),
                        "queries_by_type": by_type, "top_k": 5,
                        "context_token_cap": CONTEXT_CAP,
                        "reference_date": REFERENCE_DATE, "repeats": repeats,
                        "note": "Deterministic synthetic corpus with controlled "
                                "distractors (wrong-domain, expired, hypothetical, "
                                "contradicted, verbose duplicate, multi-hop). "
                                "Identical corpus/queries/top_k/token cap for all "
                                "systems; baseline sees the same content text with "
                                "no metadata. Demonstrates mechanism effects, not "
                                "real-world retrieval quality."},
            "systems": systems}




# ================= benchmark v3: plain dense-vector vs metadata-carrying ====
# Same v2 corpus/queries/top_k/token cap. Comparator: plain dense-vector
# RAG — the SAME hashing embeddings as bare vectors, cosine top-5,
# full-chunk context, unguarded answer, no metadata carried or consulted.
# MCA-X: metadata-carrying vector retrieval inside the full pipeline
# (envelope filters/rerank/citations, hypergraph expansion, compact
# context, unsupported-conclusion guard). Extra metrics: metadata
# completeness (% hits carrying epistemic+temporal+provenance envelope)
# and stale-hit rate (% hits that are expired or contradicted at the
# reference date, judged from ground-truth record state for both systems).
# Synthetic mechanism test — see docs/BENCHMARKS.md caveats; real-corpus
# evaluation is mca_x/evaluate.py.
from . import embeddings as _emb
from . import envelope as _env

def _is_stale_hit(record, reference=REFERENCE_DATE):
    vu = record.get("valid_until")
    return (record["epistemic_status"] == "CONTRADICTED"
            or bool(vu and str(reference) > str(vu)))

def run_benchmark_v3(repeats: int = 1) -> dict:
    store = Store(":memory:")
    queries = build_benchmark_corpus(store)
    n_records = store.counts("bench")["records"]
    records = {r["record_id"]: r for r in
               store.list_records("bench", include_archived=True)}
    bare_vectors = {row["record_id"]: row["vector"] for row in
                    store.embedding_rows("bench", "euclidean-hash-v1",
                                         include_archived=True)}
    systems = {}

    # --- plain dense-vector RAG (bare vectors, no metadata) ---
    per_query, latencies, tokens, unsupported, citations = [], [], [], [], []
    meta_complete, stale_hits, total_hits = 0, 0, 0
    multihop_hits = multihop_total = 0
    for q in queries:
        ids = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            qvec = _emb.embed(q["query"], "euclidean-hash-v1")["vector"]
            scored = sorted((( _emb.cosine(qvec, vec), rid)
                             for rid, vec in bare_vectors.items()), reverse=True)
            ids = [rid for _score, rid in scored[:5]]
            latencies.append((time.perf_counter() - t0) * 1000)
        per_query.append(_id_metrics(ids, q["relevant"]))
        context = "\n\n".join(records[rid]["content"] for rid in ids)
        tokens.append(retrieval.estimate_tokens(context))
        results = [{"record": records[rid]} for rid in ids]
        ans = _orch.compose_answer(q["query"], results, guarded=False,
                                   reference_date=REFERENCE_DATE)
        unsupported.append(ans["unsupported_rate"])
        citations.append(ans["citation_coverage"])
        for rid in ids:
            total_hits += 1
            # bare-vector hits carry no envelope at all
            if _is_stale_hit(records[rid]):
                stale_hits += 1
        if q["type"] == "multi_hop":
            multihop_total += 1
            if q["answer_id"] in ids[:5]:
                multihop_hits += 1
    agg = {m: round(statistics.mean(x[m] for x in per_query), 4)
           for m in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")}
    agg.update({
        "evidence_coverage": round(statistics.mean(
            1.0 if x["recall_at_k"] > 0 else 0.0 for x in per_query), 4),
        "multi_hop_accuracy": round(multihop_hits / max(1, multihop_total), 4),
        "provenance_citation_coverage": round(statistics.mean(citations), 4),
        "unsupported_conclusion_rate": round(statistics.mean(unsupported), 4),
        "mean_context_tokens": round(statistics.mean(tokens), 1),
        "metadata_completeness": 0.0,
        "stale_hit_rate": round(stale_hits / max(1, total_hits), 4),
        "latency_ms": {"p50": round(_percentile(latencies, 50), 3),
                       "p95": round(_percentile(latencies, 95), 3)}})
    systems["plain_dense_vector_rag"] = agg

    # --- MCA-X metadata-carrying retrieval (full pipeline) ---
    per_query, latencies, tokens, unsupported, citations = [], [], [], [], []
    meta_complete = stale_hits = total_hits = 0
    multihop_hits = multihop_total = 0
    for q in queries:
        best = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            best = retrieval.search(store, q["query"], tenant="bench", top_k=5,
                                    max_context_tokens=CONTEXT_CAP,
                                    reference_date=REFERENCE_DATE,
                                    **_SYSTEMS_V2["mca_x"])
            latencies.append((time.perf_counter() - t0) * 1000)
        ids = [r["record"]["record_id"] for r in best["results"]]
        per_query.append(_id_metrics(ids, q["relevant"]))
        tokens.append(best["context_tokens_estimate"])
        ans = _orch.compose_answer(q["query"], best["results"], guarded=True,
                                   contradictions=best["contradictions"],
                                   reference_date=REFERENCE_DATE)
        unsupported.append(ans["unsupported_rate"])
        citations.append(ans["citation_coverage"])
        for r in best["results"]:
            total_hits += 1
            if _env.is_complete(r.get("metadata_envelope")):
                meta_complete += 1
            if _is_stale_hit(r["record"]):
                stale_hits += 1
        if q["type"] == "multi_hop":
            multihop_total += 1
            if q["answer_id"] in ids[:5]:
                multihop_hits += 1
    agg = {m: round(statistics.mean(x[m] for x in per_query), 4)
           for m in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")}
    agg.update({
        "evidence_coverage": round(statistics.mean(
            1.0 if x["recall_at_k"] > 0 else 0.0 for x in per_query), 4),
        "multi_hop_accuracy": round(multihop_hits / max(1, multihop_total), 4),
        "provenance_citation_coverage": round(statistics.mean(citations), 4),
        "unsupported_conclusion_rate": round(statistics.mean(unsupported), 4),
        "mean_context_tokens": round(statistics.mean(tokens), 1),
        "metadata_completeness": round(meta_complete / max(1, total_hits), 4),
        "stale_hit_rate": round(stale_hits / max(1, total_hits), 4),
        "latency_ms": {"p50": round(_percentile(latencies, 50), 3),
                       "p95": round(_percentile(latencies, 95), 3)}})
    systems["mca_x_metadata_vectors"] = agg

    return {"dataset": {"records": n_records, "queries": len(queries),
                        "top_k": 5, "context_token_cap": CONTEXT_CAP,
                        "reference_date": REFERENCE_DATE, "repeats": repeats,
                        "note": "Same synthetic v2 corpus/queries/budget. Plain "
                                "dense baseline uses the identical hashing "
                                "embeddings as bare vectors (cosine top-5, "
                                "full chunks, unguarded, no metadata). "
                                "Mechanism demonstration, not a real-world "
                                "quality claim; see mca_x/evaluate.py for "
                                "operator-corpus evaluation."},
            "systems": systems}


if __name__ == "__main__":
    main()
