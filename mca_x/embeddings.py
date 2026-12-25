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

# ---------------- metadata-carrying embeddings + model adapter (v0.3.0) ----
# The hashing embedding above is a lexical baseline, NOT a trained semantic
# model. A trained model plugs in through the OpenAI-compatible /embeddings
# adapter below; its vectors are wrapped in the identical MetadataEnvelope,
# so swapping hashing -> trained changes only the space metadata in the
# envelope, nothing downstream (search filters, reranking, citations).
import json as _json
import os as _os
import urllib.request as _urlreq
from . import envelope as _env

def embed_with_envelope(text: str, record: dict, space_id: str = "euclidean-hash-v1") -> dict:
    """Vector + full epistemic/temporal/provenance envelope."""
    e = embed(text, space_id)
    env = _env.build_envelope(record, e["space"])
    return {"space": e["space"], "vector": e["vector"],
            "metadata_envelope": env, "metadata_hash": env["metadata_hash"]}

class OpenAICompatibleEmbeddingAdapter:
    """OpenAI-compatible POST /embeddings adapter.

    Config is env-only: MCA_X_EMBEDDING_BASE_URL, MCA_X_EMBEDDING_API_KEY,
    MCA_X_EMBEDDING_MODEL (constructor args override, for tests/operators).
    `transport(url, payload_dict, headers) -> response_dict` is injectable
    so tests stub the provider — no live call is made by the test suite.
    Gemma embedding models are excluded by the same policy as chat models.
    """
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, transport=None, timeout: int = 30,
                 batch_size: int | None = None, retries: int = 2,
                 expected_dim: int | None = None, sleep=None):
        self.model = model or _os.environ.get("MCA_X_EMBEDDING_MODEL", "")
        self.base_url = (base_url or _os.environ.get("MCA_X_EMBEDDING_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else _os.environ.get("MCA_X_EMBEDDING_API_KEY", "")
        self.transport = transport
        self.timeout = timeout
        self.batch_size = batch_size or int(_os.environ.get("MCA_X_EMBEDDING_BATCH", "64"))
        self.retries = retries
        self.expected_dim = expected_dim or (
            int(_os.environ["MCA_X_EMBEDDING_DIM"]) if _os.environ.get("MCA_X_EMBEDDING_DIM") else None)
        self._sleep = sleep
        if "gemma" in (self.model or "").lower():
            raise ValidationError(f"embedding model '{self.model}' is excluded by policy (no Gemma)")

    @property
    def configured(self) -> bool:
        return bool(self.model and (self.base_url or self.transport))

    def space(self, dim: int) -> dict:
        return {"space_id": f"openai-compatible:{self.model}", "geometry": "euclidean",
                "model": self.model, "version": "1", "dim": dim}

    def _call_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        headers = {"Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                if self.transport is not None:
                    data = self.transport(self.base_url + "/embeddings", payload, headers)
                else:
                    req = _urlreq.Request(self.base_url + "/embeddings",
                                          data=_json.dumps(payload).encode(), headers=headers)
                    with _urlreq.urlopen(req, timeout=self.timeout) as resp:
                        data = _json.loads(resp.read().decode())
                rows = sorted(data["data"], key=lambda r: r.get("index", 0))
                vectors = [list(map(float, r["embedding"])) for r in rows]
                if len(vectors) != len(texts):
                    raise ValidationError(
                        f"embedding provider returned {len(vectors)} vectors for {len(texts)} inputs")
                dims = {len(v) for v in vectors}
                if len(dims) != 1:
                    raise ValidationError(f"embedding provider returned inconsistent dims {dims}")
                if self.expected_dim and dims and dims != {self.expected_dim}:
                    raise ValidationError(
                        f"embedding dim {dims} != MCA_X_EMBEDDING_DIM {self.expected_dim}; "
                        "refusing to mix dimensions in one space")
                return vectors
            except ValidationError:
                raise
            except Exception as e:  # transient provider/network failure: retry
                last_error = e
                if attempt < self.retries:
                    import time as _time
                    (self._sleep or _time.sleep)(min(2 ** attempt, 8))
        raise ValidationError(f"embedding provider failed after {self.retries + 1} attempts: "
                              f"{type(last_error).__name__}: {str(last_error)[:200]}")

    def _call(self, texts: list[str]) -> list[list[float]]:
        if not self.configured:
            raise ValidationError("embedding adapter not configured "
                                  "(set MCA_X_EMBEDDING_BASE_URL and MCA_X_EMBEDDING_MODEL)")
        out = []
        for i in range(0, len(texts), max(1, self.batch_size)):
            out.extend(self._call_batch(texts[i:i + self.batch_size]))
        return out

    def embed_texts(self, texts: list[str], records: list[dict] | None = None) -> list[dict]:
        """Vectors wrapped in the identical envelope schema as hashing ones.
        `records` (optional, parallel to texts) supplies the metadata."""
        vectors = self._call(list(texts))
        out = []
        for i, vec in enumerate(vectors):
            space = self.space(len(vec))
            item = {"space": space, "vector": vec}
            if records is not None:
                env = _env.build_envelope(records[i], space)
                item["metadata_envelope"] = env
                item["metadata_hash"] = env["metadata_hash"]
            out.append(item)
        return out

    def embed_one(self, text: str, record: dict | None = None) -> dict:
        return self.embed_texts([text], [record] if record is not None else None)[0]


class LocalSentenceTransformerAdapter:
    """Optional local trained embeddings via sentence-transformers
    (pip install 'mca-x[local-embeddings]'). Lazy import; same envelope."""
    def __init__(self, model: str | None = None):
        self.model = model or _os.environ.get("MCA_X_EMBEDDING_LOCAL_MODEL", "")
        if "gemma" in (self.model or "").lower():
            raise ValidationError(f"embedding model '{self.model}' is excluded by policy (no Gemma)")
        self._encoder = None
    @property
    def configured(self) -> bool:
        return bool(self.model)
    def _load(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ValidationError("local embeddings need the optional extra: "
                                      "pip install 'mca-x[local-embeddings]'")
            self._encoder = SentenceTransformer(self.model)
        return self._encoder
    def embed_texts(self, texts, records=None):
        encoder = self._load()
        vectors = encoder.encode(list(texts), normalize_embeddings=True)
        out = []
        for i, vec in enumerate(vectors):
            vec = [float(x) for x in vec]
            space = {"space_id": f"sentence-transformers:{self.model}",
                     "geometry": "euclidean", "model": self.model,
                     "version": "1", "dim": len(vec)}
            item = {"space": space, "vector": vec}
            if records is not None:
                env = _env.build_envelope(records[i], space)
                item["metadata_envelope"] = env
                item["metadata_hash"] = env["metadata_hash"]
            out.append(item)
        return out
    def embed_one(self, text, record=None):
        return self.embed_texts([text], [record] if record is not None else None)[0]

def embedding_adapter_from_env():
    """Real provider if configured, else None (hashing dev/offline fallback).
    Works with hosted OpenAI-compatible providers, Ollama, llama.cpp server
    and vLLM — all expose POST /v1/embeddings."""
    if _os.environ.get("MCA_X_EMBEDDING_LOCAL_MODEL"):
        return LocalSentenceTransformerAdapter()
    adapter = OpenAICompatibleEmbeddingAdapter()
    return adapter if adapter.configured else None

def provider_status() -> dict:
    """Surfaced in /ready and startup logs. Hashing is an explicit
    dev/offline fallback, never silently production semantic search."""
    if _os.environ.get("MCA_X_EMBEDDING_LOCAL_MODEL"):
        return {"mode": "local_sentence_transformers",
                "model": _os.environ["MCA_X_EMBEDDING_LOCAL_MODEL"],
                "production_semantic": True, "configured": True}
    adapter = OpenAICompatibleEmbeddingAdapter()
    if adapter.configured:
        return {"mode": "openai_compatible", "model": adapter.model,
                "base_url_configured": bool(adapter.base_url),
                "production_semantic": True, "configured": True}
    return {"mode": "hashing_fallback", "model": "hashing-tf",
            "production_semantic": False, "configured": False,
            "warning": "Hashing embeddings are a lexical dev/offline fallback, "
                       "not trained semantic search. Set MCA_X_EMBEDDING_BASE_URL + "
                       "MCA_X_EMBEDDING_MODEL (hosted/Ollama/llama.cpp/vLLM) or "
                       "MCA_X_EMBEDDING_LOCAL_MODEL for production."}
