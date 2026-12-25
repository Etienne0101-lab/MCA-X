"""Geometric embedding engine: Euclidean + Poincaré-ball hyperbolic.

Local deterministic hashing embeddings (no model download, reproducible,
CPU/Android-friendly). They are a lexical-semantic baseline, not a trained
semantic model — swap in a real embedding model via the same space metadata.
Embedding spaces are versioned; incompatible spaces are never compared
without an explicit transformation.
"""
from __future__ import annotations
import hashlib, math
from .util import content_tokens, IncompatibleEmbeddingError, ValidationError

SPACES = {
 "euclidean-hash-v1": {"space_id":"euclidean-hash-v1","geometry":"euclidean","model":"hashing-tf","version":"1","dim":64},
 "poincare-hash-v1": {"space_id":"poincare-hash-v1","geometry":"poincare","model":"hashing-tf-projected","version":"1","dim":64,"curvature":-1.0},
}

def hashing_embedding(text: str, dim: int = 64) -> list[float]:
    vec = [0.0]*dim
    for tok in content_tokens(text):
        h = hashlib.sha256(tok.encode()).digest()
        idx = int.from_bytes(h[:4],"little") % dim
        sign = 1.0 if h[4] % 2 == 0 else -1.0
        vec[idx] += sign
        # secondary projection reduces collision impact
        idx2 = int.from_bytes(h[5:9],"little") % dim
        vec[idx2] += 0.5 * (-sign)
    norm = math.sqrt(sum(v*v for v in vec))
    return [v/norm for v in vec] if norm else vec

def cosine(a, b) -> float:
    if len(a) != len(b): raise IncompatibleEmbeddingError("dimension mismatch")
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
    if not na or not nb: return 0.0
    return sum(x*y for x,y in zip(a,b))/(na*nb)

def project_to_ball(vec, radius: float = 0.99):
    """Project into open Poincaré ball (numerically safe clipping)."""
    norm = math.sqrt(sum(v*v for v in vec))
    if norm == 0: return list(vec)
    # tanh squashing maps any norm into (0, radius): hierarchy depth ~ norm
    target = radius * math.tanh(norm)
    return [v/norm*target for v in vec]

def poincare_distance(a, b, curvature: float = -1.0) -> float:
    """Numerically stable Poincaré-ball distance (curvature -1 default)."""
    if len(a) != len(b): raise IncompatibleEmbeddingError("dimension mismatch")
    c = abs(curvature)
    a = project_to_ball(a, 1.0/math.sqrt(c)-1e-7) if c else list(a)
    b = project_to_ball(b, 1.0/math.sqrt(c)-1e-7) if c else list(b)
    na = sum(x*x for x in a); nb = sum(x*x for x in b)
    diff = sum((x-y)**2 for x,y in zip(a,b))
    denom = max((1-c*na)*(1-c*nb), 1e-15)
    arg = 1 + 2*c*diff/denom
    return math.acosh(max(arg, 1.0))/math.sqrt(c)

def hierarchy_depth(vec) -> float:
    """Distance from origin: deeper/more specific concepts sit nearer boundary."""
    return poincare_distance(vec, [0.0]*len(vec))

def check_compatible(space_a: dict, space_b: dict) -> None:
    for k in ("geometry","dim","model","version"):
        if space_a.get(k) != space_b.get(k):
            raise IncompatibleEmbeddingError(
                f"incompatible embedding spaces: {k} {space_a.get(k)!r} != {space_b.get(k)!r}; "
                "explicit transformation required")

def embed(text: str, space_id: str = "euclidean-hash-v1") -> dict:
    space = SPACES.get(space_id)
    if not space: raise ValidationError(f"unknown embedding space '{space_id}'")
    vec = hashing_embedding(text, space["dim"])
    if space["geometry"] == "poincare":
        # scale by token count so richer/specific text sits deeper
        depth_scale = min(1.0 + 0.15*len(content_tokens(text)), 3.0)
        vec = project_to_ball([v*depth_scale for v in vec])
    return {"space": dict(space), "vector": vec}

def similarity(emb_a: dict, emb_b: dict) -> float:
    check_compatible(emb_a["space"], emb_b["space"])
    if emb_a["space"]["geometry"] == "poincare":
        return 1.0/(1.0+poincare_distance(emb_a["vector"], emb_b["vector"]))
    return cosine(emb_a["vector"], emb_b["vector"])

def route_embedding(task: str) -> str:
    """Embedding router: hierarchy/taxonomy tasks -> hyperbolic, else Euclidean."""
    t = (task or "").lower()
    if any(k in t for k in ("hierarch","taxonom","ontology","ancestor","descendant","tree","classification")):
        return "poincare-hash-v1"
    return "euclidean-hash-v1"
