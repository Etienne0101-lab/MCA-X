"""Hyperdimensional computing / vector symbolic architecture (supported
auxiliary index; disable endpoints with MCA_X_HDC=0).

Bipolar hypervectors with bind/bundle/role-filler composition and associative
cleanup. Approximate by construction: fixed-dimensional symbolic memory is
NOT lossless or unlimited-capacity. The authoritative symbolic store is the
SQLite memory/hypergraph; HDC is an auxiliary associative index only.
"""
from __future__ import annotations
import hashlib, random

class HypervectorSpace:
    def __init__(self, dim: int = 2048, seed: int = 42):
        self.dim, self.seed = dim, seed
        self._cache: dict[str, list[int]] = {}
    def vector(self, symbol: str) -> list[int]:
        if symbol not in self._cache:
            h = int.from_bytes(hashlib.sha256(f"{self.seed}:{symbol}".encode()).digest()[:8], "little")
            rng = random.Random(h)
            self._cache[symbol] = [1 if rng.random() < 0.5 else -1 for _ in range(self.dim)]
        return self._cache[symbol]
    @staticmethod
    def bind(a, b): return [x*y for x, y in zip(a, b)]           # XOR-like, self-inverse
    @staticmethod
    def bundle(vectors):
        if not vectors: raise ValueError("bundle needs at least one vector")
        dim = len(vectors[0]); out = []
        for i in range(dim):
            s = sum(v[i] for v in vectors)
            out.append(1 if s > 0 else (-1 if s < 0 else vectors[0][i]))
        return out
    @staticmethod
    def similarity(a, b) -> float:
        return sum(x*y for x, y in zip(a, b)) / len(a)
    def encode_record(self, role_filler: dict) -> list[int]:
        return self.bundle([self.bind(self.vector(r), self.vector(f)) for r, f in role_filler.items()])
    def cleanup(self, probe, candidates: list[str], top_k: int = 3):
        scored = sorted(((self.similarity(probe, self.vector(c)), c) for c in candidates), reverse=True)
        return [{"symbol": c, "similarity": round(s, 4)} for s, c in scored[:top_k]]
    def unbind_filler(self, record_vec, role: str, candidates: list[str]):
        return self.cleanup(self.bind(record_vec, self.vector(role)), candidates)
    def capacity_report(self, n_symbols: int = 200) -> dict:
        """Measured collision/noise behaviour, not theoretical claims."""
        syms = [f"sym_{i}" for i in range(n_symbols)]
        vecs = [self.vector(s) for s in syms]
        max_sim = 0.0
        for i in range(min(n_symbols, 60)):
            for j in range(i+1, min(n_symbols, 60)):
                max_sim = max(max_sim, abs(self.similarity(vecs[i], vecs[j])))
        # noise tolerance: flip 10% of bits, cleanup should still recover
        probe = list(vecs[0]); flips = self.dim // 10
        for i in range(flips): probe[i] = -probe[i]
        recovered = self.cleanup(probe, syms, 1)[0]["symbol"] == syms[0]
        # bundle capacity: bundle k items, check member similarity decay
        bundle_sims = {}
        for k in (2, 4, 8, 16, 32):
            b = self.bundle(vecs[:k])
            bundle_sims[k] = round(self.similarity(b, vecs[0]), 4)
        return {"dim": self.dim, "symbols_tested": n_symbols,
                "max_pairwise_abs_similarity_sample": round(max_sim, 4),
                "noise_10pct_recovered": recovered,
                "bundle_member_similarity_by_size": bundle_sims,
                "note": "Approximate associative memory; authoritative records live in SQLite."}

# ---------------- metadata-carrying bindings (v0.3.0) ----------------
from . import envelope as _env

def _hdc_space(dim):
    return {"space_id": f"hdc-bipolar-{dim}", "geometry": "hyperdimensional",
            "model": "bipolar-vsa", "version": "1", "dim": dim}

def encode_record_with_envelope(space: HypervectorSpace, role_filler: dict,
                                envelope: dict) -> dict:
    """Role-filler binding carrying the record's full envelope. The
    envelope's space is re-stamped to the HDC space; every epistemic /
    temporal / provenance field is preserved and re-hashed."""
    env = dict(envelope)
    env["kind"] = "hdc_binding"
    env["embedding_space"] = _hdc_space(space.dim)
    env["metadata_hash"] = _env.metadata_hash(env)
    return {"vector": space.encode_record(role_filler),
            "role_filler": dict(role_filler),
            "metadata_envelope": env, "metadata_hash": env["metadata_hash"]}

def cleanup_with_envelope(space: HypervectorSpace, binding: dict,
                          candidates: list[str], top_k: int = 3) -> dict:
    """Associative cleanup; the binding's envelope returns intact."""
    return {"results": space.cleanup(binding["vector"], candidates, top_k),
            "metadata_envelope": binding["metadata_envelope"],
            "metadata_hash": binding["metadata_hash"]}

def unbind_filler_with_envelope(space: HypervectorSpace, binding: dict,
                                role: str, candidates: list[str]) -> dict:
    return {"results": space.unbind_filler(binding["vector"], role, candidates),
            "metadata_envelope": binding["metadata_envelope"],
            "metadata_hash": binding["metadata_hash"]}
