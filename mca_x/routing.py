"""EXPERIMENTAL learned routing (flag off by default).

Deterministic routing is the production path. This module collects validated
routing examples and trains a simple centroid classifier, evaluated against
the deterministic baseline. Gumbel-Softmax / straight-through estimators /
GRPO / bi-level optimization are research-only: they matter only if the
router is trained end-to-end, and must not enter production until they beat
the deterministic baseline on measured routing accuracy/latency/stability.
"""
from __future__ import annotations
import math, os
from . import embeddings as emb
from . import retrieval

def learned_routing_enabled() -> bool:
    return os.environ.get("MCA_X_LEARNED_ROUTING", "").lower() in ("1","true","yes")

class CentroidRouter:
    def __init__(self): self.centroids = {}
    def train(self, examples: list[dict]):
        by_domain: dict[str, list] = {}
        for ex in examples:
            by_domain.setdefault(ex["domain_id"], []).append(emb.hashing_embedding(ex["query"]))
        self.centroids = {}
        for domain, vecs in by_domain.items():
            dim = len(vecs[0])
            mean = [sum(v[i] for v in vecs)/len(vecs) for i in range(dim)]
            norm = math.sqrt(sum(x*x for x in mean)) or 1.0
            self.centroids[domain] = [x/norm for x in mean]
        return {"domains": sorted(self.centroids), "examples": len(examples)}
    def predict(self, query: str) -> dict:
        if not self.centroids: return {"domain_id": "general_knowledge", "confidence": 0.0, "router": "centroid (untrained)"}
        vec = emb.hashing_embedding(query)
        scored = sorted(((emb.cosine(vec, c), d) for d, c in self.centroids.items()), reverse=True)
        # softmax over similarities for a calibrated-ish confidence display
        exps = [math.exp(s*5) for s, _ in scored]; total = sum(exps)
        return {"domain_id": scored[0][1], "confidence": round(exps[0]/total, 4),
                "alternatives": [{"domain_id": d, "similarity": round(s,4)} for s, d in scored[1:3]],
                "router": "centroid (experimental)"}
    def evaluate(self, examples: list[dict], domains: list[dict]) -> dict:
        if not examples: return {"examples": 0}
        learned_correct = det_correct = 0
        for ex in examples:
            if self.predict(ex["query"])["domain_id"] == ex["domain_id"]: learned_correct += 1
            det = retrieval.classify_domains(ex["query"], domains)
            if det and det[0]["domain_id"] == ex["domain_id"]: det_correct += 1
        n = len(examples)
        return {"examples": n, "learned_accuracy": round(learned_correct/n, 4),
                "deterministic_accuracy": round(det_correct/n, 4),
                "promote_to_production": False,
                "note": "Promotion requires beating deterministic baseline on held-out data; not automatic."}
