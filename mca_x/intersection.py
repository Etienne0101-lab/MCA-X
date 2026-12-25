"""Domain intersection engine: controlled cross-domain reasoning.

Builds a task-scoped, versioned intersection schema with explicit adapters.
Source records are never overwritten; embedding spaces are never merged
blindly (incompatible spaces are reported, not averaged).
"""
from __future__ import annotations
from .util import ValidationError, new_id, now_iso

# Explicit terminology adapters: (domain_a term, domain_b term) -> canonical
TERMINOLOGY_MAP = {
    ("vulnerability","defect"): "security_defect",
    ("law","force"): None,  # deliberately NOT equivalent across legal/physics
    ("energy","power"): None,
    ("cell","cell"): "cell (ambiguous: biology vs electrochemistry — qualify by domain)",
    ("model","model"): "model (qualify: mathematical vs ML vs physical)",
    ("field","field"): "field (qualify: physics vs database vs algebraic)",
}

def build_intersection(store, domain_ids: list[str], tenant="default", query="") -> dict:
    if len(domain_ids) < 2: raise ValidationError("intersection requires at least 2 domains")
    domains = [store.get_domain(d, tenant) for d in domain_ids]
    records_by_domain = {d: store.list_records(tenant, domain_ids=[d]) for d in domain_ids}
    # shared entities: entity ids appearing in records of >1 domain
    entity_domains: dict[str, set] = {}
    for d, recs in records_by_domain.items():
        for r in recs:
            for eid in r.get("entity_ids") or []:
                entity_domains.setdefault(eid, set()).add(d)
    shared_entities = [{"entity_id": eid, "domains": sorted(ds),
                        "canonical_id": f"canon:{eid}"}
                       for eid, ds in sorted(entity_domains.items()) if len(ds) > 1]
    # shared concepts: overlapping ontology/type vocabulary
    vocab = {d["domain_id"]: set((d.get("type_definitions") or {}).keys()) for d in domains}
    shared_concepts = sorted(set.intersection(*vocab.values())) if vocab else []
    # compatibility from registry declarations
    compat = {}
    for d in domains:
        compat[d["domain_id"]] = [c for c in d.get("cross_domain_compatibility", []) if c in domain_ids]
    # contradictions spanning the intersection
    all_ids = {r["record_id"] for recs in records_by_domain.values() for r in recs}
    contradictions = [c for c in store.detect_contradictions(tenant)
                      if c["record_id"] in all_ids or c.get("contradicts") in all_ids]
    adapters = []
    for d in domains:
        adapters.append({"domain_id": d["domain_id"], "schema_version": d.get("schema_version"),
                         "adapter": f"{d['domain_id']}@{d.get('schema_version')} -> intersection/1.0",
                         "preserved_invariants": d.get("validation_rules", []),
                         "required_evidence": d.get("required_evidence", [])})
    return {
        "intersection_id": new_id("ix_"), "version": "1.0", "created_at": now_iso(),
        "query": query, "domains": domain_ids,
        "shared_entities": shared_entities,
        "entity_id_mapping": {s["entity_id"]: s["canonical_id"] for s in shared_entities},
        "shared_concepts": shared_concepts,
        "terminology_resolution": {f"{a}|{b}": v for (a, b), v in TERMINOLOGY_MAP.items()},
        "cross_domain_compatibility": compat,
        "adapters": adapters,
        "contradictions": contradictions,
        "record_counts": {d: len(recs) for d, recs in records_by_domain.items()},
        "embedding_policy": "Embedding spaces remain separate; cross-space comparison requires an explicit transformation.",
        "source_records_modified": False,
    }

def unified_context(store, domain_ids, query, tenant="default", top_k=8) -> dict:
    from . import retrieval
    ix = build_intersection(store, domain_ids, tenant, query)
    result = retrieval.search(store, query, tenant=tenant, top_k=top_k, domain_ids=domain_ids)
    return {"intersection": ix, "retrieval": result,
            "context": result["context"]}
