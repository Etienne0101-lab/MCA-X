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
    return {"dataset": {"seed": seed, "queries": len(QUERIES), "repeats": repeats,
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

if __name__ == "__main__":
    main()
