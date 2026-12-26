"""Learned routing with an evaluation gate (v0.5.0 build-out).

Deterministic keyword routing is the default production path. A centroid
classifier trained on consented routing examples may take over ONLY when
the gate proves it: on a deterministic held-out split it must beat the
deterministic baseline by a configured margin. The gate re-evaluates on
every refresh; if accuracy regresses below the margin the learned router
auto-disables and deterministic routing resumes. Collection is opt-in:
examples are stored only with an explicit consent flag.

Gumbel-Softmax / straight-through estimators / GRPO / bi-level
optimization are documented research directions, not components: there is
no code for them and none is implied.
"""
from __future__ import annotations
import hashlib, math, os
from . import embeddings as emb
from . import retrieval
from .util import ValidationError

def learned_routing_mode() -> str:
    """'auto' (gate decides, default) | 'off' (deterministic only)."""
    value = os.environ.get("MCA_X_LEARNED_ROUTING", "auto").lower()
    if value in ("0", "false", "no", "off"):
        return "off"
    return "auto"

def learned_routing_enabled() -> bool:
    """Backward-compatible: True unless explicitly disabled. The gate,
    not this flag, decides whether the learned router actually routes."""
    return learned_routing_mode() == "auto"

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
        exps = [math.exp(s*5) for s, _ in scored]; total = sum(exps)
        return {"domain_id": scored[0][1], "confidence": round(exps[0]/total, 4),
                "alternatives": [{"domain_id": d, "similarity": round(s,4)} for s, d in scored[1:3]],
                "router": "centroid (learned, gate-approved)"}
    def evaluate(self, examples: list[dict], domains: list[dict],
                 margin: float = 0.05) -> dict:
        if not examples: return {"examples": 0, "promote_to_production": False}
        learned_correct = det_correct = 0
        for ex in examples:
            if self.predict(ex["query"])["domain_id"] == ex["domain_id"]: learned_correct += 1
            det = retrieval.classify_domains(ex["query"], domains)
            if det and det[0]["domain_id"] == ex["domain_id"]: det_correct += 1
        n = len(examples)
        learned_acc = learned_correct/n
        det_acc = det_correct/n
        return {"examples": n, "learned_accuracy": round(learned_acc, 4),
                "deterministic_accuracy": round(det_acc, 4),
                "margin": margin,
                "promote_to_production": learned_acc >= det_acc + margin,
                "note": "Gate decision on the examples given; RoutingGate "
                        "applies it to a held-out split."}

def _holdout_split(examples, holdout_fraction):
    """Deterministic split: same examples -> same split, every run."""
    train, holdout = [], []
    for ex in examples:
        digest = hashlib.sha256(
            f"{ex['domain_id']}\x00{ex['query']}".encode()).digest()
        bucket = int.from_bytes(digest[:4], "big") / 2**32
        (holdout if bucket < holdout_fraction else train).append(ex)
    return train, holdout

class RoutingGate:
    """Auto-enable/disable learned routing on held-out evidence.

    refresh(examples, domains): splits deterministically, trains on the
    train split, evaluates both routers on the held-out split. Enables
    only if examples >= min_examples, holdout >= min_holdout, and
    learned_accuracy >= deterministic_accuracy + margin. Any later
    refresh that fails the margin disables it again (regression guard).
    When enabled, the serving router is retrained on ALL examples.
    """

    def __init__(self, margin: float = 0.05, min_examples: int = 20,
                 min_holdout: int = 5, holdout_fraction: float = 0.25,
                 mode: str | None = None):
        self.margin = margin
        self.min_examples = min_examples
        self.min_holdout = min_holdout
        self.holdout_fraction = holdout_fraction
        self.mode = mode or learned_routing_mode()
        self.enabled = False
        self.router = CentroidRouter()
        self.last_evaluation: dict | None = None

    def refresh(self, examples: list[dict], domains: list[dict]) -> dict:
        examples = [e for e in examples if e.get("query") and e.get("domain_id")]
        train, holdout = _holdout_split(examples, self.holdout_fraction)
        evaluation = {"examples": len(examples), "train": len(train),
                      "holdout": len(holdout), "margin": self.margin,
                      "min_examples": self.min_examples,
                      "min_holdout": self.min_holdout, "mode": self.mode}
        if self.mode == "off":
            evaluation["decision"] = "disabled by MCA_X_LEARNED_ROUTING=off"
            self.enabled = False
        elif len(examples) < self.min_examples or len(holdout) < self.min_holdout \
                or not train:
            evaluation["decision"] = "insufficient consented examples; deterministic routing"
            self.enabled = False
        else:
            probe = CentroidRouter()
            probe.train(train)
            result = probe.evaluate(holdout, domains, margin=self.margin)
            evaluation.update(result)
            was_enabled = self.enabled
            self.enabled = bool(result["promote_to_production"])
            if self.enabled:
                self.router.train(examples)
                evaluation["decision"] = "learned routing enabled (held-out margin met)"
            elif was_enabled:
                evaluation["decision"] = "learned routing auto-disabled (regression below margin)"
            else:
                evaluation["decision"] = "deterministic routing (held-out margin not met)"
        evaluation["enabled"] = self.enabled
        self.last_evaluation = evaluation
        return evaluation

    def refresh_from_store(self, store, tenant="default") -> dict:
        return self.refresh(store.routing_examples(tenant),
                            store.list_domains(tenant))

    def predict(self, query: str, domains: list[dict]) -> dict:
        if self.enabled:
            return self.router.predict(query)
        det = retrieval.classify_domains(query, domains)
        top = det[0] if det else {"domain_id": "general_knowledge",
                                  "confidence": 0.0}
        return {"domain_id": top["domain_id"],
                "confidence": top.get("confidence", 0.0),
                "router": "deterministic"}

    def status(self) -> dict:
        return {"enabled": self.enabled, "mode": self.mode,
                "margin": self.margin, "min_examples": self.min_examples,
                "last_evaluation": self.last_evaluation,
                "research_directions_not_components":
                    ["Gumbel-Softmax", "straight-through estimators",
                     "GRPO", "bi-level optimization"]}

def collect_example(store, query: str, domain_id: str, tenant="default",
                    consent: bool = False) -> dict:
    """Store a routing example ONLY with explicit consent. Without it,
    nothing is written and the caller is told plainly."""
    if not query or not query.strip():
        raise ValidationError("routing example: query required")
    if not domain_id:
        raise ValidationError("routing example: domain_id required")
    if not consent:
        return {"collected": False,
                "reason": "consent flag not set; example not stored"}
    store.add_routing_example(query.strip(), domain_id, tenant, consent=True)
    return {"collected": True, "domain_id": domain_id, "consent": True}
