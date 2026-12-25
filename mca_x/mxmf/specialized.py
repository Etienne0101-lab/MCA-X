"""MXMF specialized adapters (Phase C: MXMF-6/7/9/10), honest boundaries.

- Vector quantization: TurboQuant-STYLE (random rotation + scalar
  quantization). Official TurboQuant (arXiv:2504.19874) has no official
  implementation; this is a research adapter, derivatives only, with
  measured recall@k quality gates that auto-disable failing profiles.
- KV cache: MCA-X's gateway does not own a remote model's KV cache.
  This is local session KV/activation cache-boundary infrastructure
  (compressed float-array segments, eviction, exact fallback), labelled
  as such — NOT KVTC (arXiv:2511.01815, PCA + DP bit allocation +
  entropy coding, needs model-side calibration). KVTC adapter interface
  is capability-detected and honestly unavailable here.
- Model artifacts: ZipLLM-PRINCIPLE repository (chunk dedup + XOR-delta
  + lossless), labelled as such — not the ZipLLM system (tensor-level
  dedup over safetensors families; arXiv:2505.06252 per search, the
  2511.11561 id in the commission could not be verified).
- Neural arithmetic coding: experimental interface + evaluation slot
  only, disabled by default, no fake implementation.
"""
from __future__ import annotations
import hashlib, json, math, struct, time, zlib
from collections import OrderedDict
from .. import embeddings as emb
from ..util import ValidationError, canonical_json, new_id, now_iso, sha256_hex
from .codecs import VECTOR_PROFILES, dequantize_vector, quantize_vector


# ------------------------------------------------------- vector derivatives
def make_vector_derivative(vec, profile="balanced", seed=1234):
    bits = VECTOR_PROFILES.get(profile)
    if profile == "full" or bits is None:
        return {"profile": "full", "lossy": False,
                "packed": struct.pack(f"<{len(vec)}f", *vec),
                "params": {"dim": len(vec)}}
    packed, params = quantize_vector(vec, bits, seed)
    return {"profile": profile, "lossy": True, "packed": packed,
            "params": params, "bits_per_coord": bits,
            "label": "TurboQuant-style research derivative; canonical "
                     "vector preserved separately"}


def read_vector_derivative(deriv):
    if not deriv["lossy"]:
        dim = deriv["params"]["dim"]
        return list(struct.unpack(f"<{dim}f", deriv["packed"][:dim * 4]))
    return dequantize_vector(deriv["packed"], deriv["params"])


def evaluate_vector_profile(vectors, profile, k=10, seed=1234):
    """Recall@k of quantized-derivative neighbours vs full precision,
    plus reconstruction error and storage. Real measured numbers."""
    if len(vectors) < k + 1:
        raise ValidationError("need at least k+1 vectors to evaluate")
    derivs = [make_vector_derivative(v, profile, seed) for v in vectors]
    recon = [read_vector_derivative(d) for d in derivs]
    recalls, errors = [], []
    for i, v in enumerate(vectors):
        exact = sorted((emb.cosine(v, vectors[j]), j)
                       for j in range(len(vectors)) if j != i)[-k:]
        approx = sorted((emb.cosine(recon[i], recon[j]), j)
                        for j in range(len(vectors)) if j != i)[-k:]
        recalls.append(len({j for _, j in exact} & {j for _, j in approx}) / k)
        errors.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(v, recon[i]))
                                / len(v)))
    raw = sum(len(v) * 4 for v in vectors)
    stored = sum(len(d["packed"]) for d in derivs)
    return {"profile": profile, "vectors": len(vectors), "k": k,
            "recall_at_k": round(sum(recalls) / len(recalls), 4),
            "rmse": round(sum(errors) / len(errors), 6),
            "raw_bytes": raw, "stored_bytes": stored,
            "ratio": round(raw / max(1, stored), 3)}


class VectorProfileGate:
    """Quality gate: a profile below the recall floor is auto-disabled."""
    def __init__(self, min_recall=0.8):
        self.min_recall = min_recall
        self.disabled = {}

    def check(self, vectors, profile, k=10):
        result = evaluate_vector_profile(vectors, profile, k)
        result["gate_min_recall"] = self.min_recall
        result["enabled"] = result["recall_at_k"] >= self.min_recall
        if not result["enabled"]:
            self.disabled[profile] = result
        return result

    def assert_enabled(self, profile):
        if profile in self.disabled:
            raise ValidationError(
                f"vector profile '{profile}' auto-disabled by quality gate "
                f"(recall {self.disabled[profile]['recall_at_k']} < "
                f"{self.min_recall}); canonical vectors remain authoritative")


# ---------------------------------------------------------------- KV cache
class SessionKVCache:
    """Local session KV/activation cache-boundary infrastructure.

    Stores per-session float-array segments (keys/values per layer)
    compressed via vector quantization (lossy, configurable) or zlib
    (exact fallback), with byte-budget LRU eviction and metadata.
    NOT KVTC: no PCA calibration, no RoPE handling, no model integration
    — MCA-X does not own remote model KV state. The KVTC adapter below
    is capability-detected and unavailable in this environment.
    """

    def __init__(self, budget_bytes=64 * 1024 * 1024, bits=4, exact=False):
        self.budget = budget_bytes
        self.bits = bits
        self.exact = exact
        self._sessions = OrderedDict()  # session -> {layer: entry}
        self._bytes = 0
        self.evictions = 0

    def put(self, session_id, layer, keys, values):
        entry = {"layer": layer, "tokens": len(keys),
                 "dim": len(keys[0]) if keys else 0,
                 "stored_at": now_iso(), "exact": self.exact}
        raw = 0; stored = 0
        for name, rows in (("keys", keys), ("values", values)):
            packed_rows = []
            for row in rows:
                raw += len(row) * 4
                if self.exact:
                    packed_rows.append(zlib.compress(
                        struct.pack(f"<{len(row)}f", *row), 6))
                else:
                    packed, params = quantize_vector(row, self.bits)
                    packed_rows.append((packed, params))
            entry[name] = packed_rows
            stored += sum(len(p[0]) if isinstance(p, tuple) else len(p)
                          for p in packed_rows)
        entry["raw_bytes"] = raw; entry["stored_bytes"] = stored
        sess = self._sessions.setdefault(session_id, {})
        if layer in sess:
            self._bytes -= sess[layer]["stored_bytes"]
        sess[layer] = entry
        self._bytes += stored
        self._sessions.move_to_end(session_id)
        while self._bytes > self.budget and len(self._sessions) > 1:
            old_id, old = self._sessions.popitem(last=False)
            self._bytes -= sum(e["stored_bytes"] for e in old.values())
            self.evictions += 1
        return {"session_id": session_id, "layer": layer,
                "raw_bytes": raw, "stored_bytes": stored,
                "ratio": round(raw / max(1, stored), 3)}

    def get(self, session_id, layer):
        sess = self._sessions.get(session_id)
        if not sess or layer not in sess:
            return None
        self._sessions.move_to_end(session_id)
        entry = sess[layer]
        out = {}
        for name in ("keys", "values"):
            rows = []
            for p in entry[name]:
                if entry["exact"]:
                    raw = zlib.decompress(p)
                    rows.append(list(struct.unpack(f"<{len(raw)//4}f", raw)))
                else:
                    rows.append(dequantize_vector(p[0], p[1]))
            out[name] = rows
        out["metadata"] = {k: entry[k] for k in
                           ("layer", "tokens", "dim", "stored_at", "exact",
                            "raw_bytes", "stored_bytes")}
        return out

    def stats(self):
        raw = sum(e["raw_bytes"] for s in self._sessions.values()
                  for e in s.values())
        return {"sessions": len(self._sessions), "stored_bytes": self._bytes,
                "raw_bytes": raw,
                "ratio": round(raw / max(1, self._bytes), 3),
                "budget_bytes": self.budget, "evictions": self.evictions,
                "label": "local KV cache-boundary infrastructure, not KVTC"}


def kvtc_status():
    return {"technology": "KVTC (arXiv:2511.01815)", "status": "unavailable",
            "reason": "no model-side KV access in MCA-X gateway; PCA "
                      "calibration + RoPE handling + entropy coding require "
                      "inference-engine integration (PyTorch/CUDA stack not "
                      "present); community implementations exist but are "
                      "not production-validated here",
            "fallback": "SessionKVCache (labelled, measured)"}


# ---------------------------------------------------------- model artifacts
class ModelArtifactRepository:
    """ZipLLM-principle artifact storage: content-addressed chunk dedup
    across versions + XOR-delta against a base version + lossless codec.
    Byte-exact reconstruction, verified by SHA-256. Not the ZipLLM system.
    """

    def __init__(self, fabric, chunk_size=65536):
        self.fabric = fabric
        self.chunk_size = chunk_size

    def _chunks(self, data: bytes):
        return [data[i:i + self.chunk_size]
                for i in range(0, len(data), self.chunk_size)] or [b""]

    def store_version(self, name, version, data: bytes, tenant="default",
                      base_version=None, provenance=None, licence=None,
                      actor="system"):
        base_chunks = []
        if base_version:
            base_chunks = self._chunks(
                self.reconstruct(name, base_version, tenant))
        manifest, deduped, delta_bytes = [], 0, 0
        for i, chunk in enumerate(self._chunks(data)):
            chunk_hash = sha256_hex(chunk)
            existing = self.fabric.conn.execute(
                "SELECT object_id FROM mxmf_objects WHERE tenant_id=? AND "
                "content_hash=? AND memory_type='model_artifact' LIMIT 1",
                (tenant, chunk_hash)).fetchone()
            if existing:
                manifest.append({"kind": "dedup",
                                 "object_id": existing["object_id"],
                                 "sha256": chunk_hash, "len": len(chunk)})
                deduped += 1
                continue
            if i < len(base_chunks) and len(base_chunks[i]) == len(chunk):
                delta = bytes(a ^ b for a, b in zip(chunk, base_chunks[i]))
                if len(zlib.compress(delta, 9)) < len(zlib.compress(chunk, 9)):
                    obj = self.fabric.put(
                        delta, tenant=tenant, actor=actor,
                        memory_type="model_artifact", fidelity="exact",
                        domain_id="model_artifacts",
                        provenance=provenance or {"source_id": name},
                        tier="T3")
                    manifest.append({"kind": "xor_delta", "base_index": i,
                                     "object_id": obj["object_id"],
                                     "sha256": chunk_hash, "len": len(chunk)})
                    delta_bytes += len(delta)
                    continue
            obj = self.fabric.put(
                chunk, tenant=tenant, actor=actor,
                memory_type="model_artifact", fidelity="exact",
                domain_id="model_artifacts",
                provenance=provenance or {"source_id": name}, tier="T3")
            manifest.append({"kind": "chunk", "object_id": obj["object_id"],
                             "sha256": chunk_hash, "len": len(chunk)})
        artifact_id = new_id("artifact_")
        self.fabric.conn.execute(
            "INSERT INTO mxmf_artifacts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (artifact_id, tenant, name, version, base_version,
             sha256_hex(data), len(data), canonical_json(manifest),
             canonical_json(provenance or {}), licence, now_iso()))
        self.fabric.conn.commit()
        stored = sum(self.fabric.get_metadata(m["object_id"], tenant)
                     ["compression"]["stored_len"] for m in manifest)
        return {"artifact_id": artifact_id, "name": name, "version": version,
                "base_version": base_version, "size": len(data),
                "sha256": sha256_hex(data), "chunks": len(manifest),
                "deduped_chunks": deduped, "stored_bytes_new": stored,
                "licence": licence,
                "label": "ZipLLM-principle (chunk dedup + XOR-delta + "
                         "lossless); not the ZipLLM system"}

    def reconstruct(self, name, version, tenant="default") -> bytes:
        row = self.fabric.conn.execute(
            "SELECT * FROM mxmf_artifacts WHERE tenant_id=? AND name=? AND "
            "version=?", (tenant, name, version)).fetchone()
        if not row:
            raise ValidationError(f"artifact {name}@{version} not found")
        manifest = json.loads(row["manifest"])
        base_chunks = []
        if any(m["kind"] == "xor_delta" for m in manifest):
            base_chunks = self._chunks(
                self.reconstruct(name, row["base_version"], tenant))
        out = bytearray()
        for m in manifest:
            data = self.fabric.get(m["object_id"], tenant)["data"]
            if m["kind"] == "xor_delta":
                base = base_chunks[m["base_index"]]
                data = bytes(a ^ b for a, b in zip(data, base))
            if sha256_hex(data) != m["sha256"]:
                raise ValidationError("artifact chunk integrity failure")
            out += data
        if sha256_hex(bytes(out)) != row["content_hash"]:
            raise ValidationError("artifact reconstruction hash mismatch")
        return bytes(out)

    def rollback(self, name, to_version, tenant="default"):
        """Rollback = reconstruct + verify the prior version byte-exact."""
        data = self.reconstruct(name, to_version, tenant)
        return {"name": name, "rolled_back_to": to_version,
                "size": len(data), "sha256": sha256_hex(data),
                "verified": True}

    def list_versions(self, name, tenant="default"):
        return [dict(r) for r in self.fabric.conn.execute(
            "SELECT artifact_id, name, version, base_version, content_hash, "
            "size, licence, created_at FROM mxmf_artifacts WHERE tenant_id=? "
            "AND name=? ORDER BY created_at", (tenant, name)).fetchall()]


# ------------------------------------------------------ neural archival
class NeuralArchiveEngine:
    """Experimental interface only (MXMF-10). Disabled by default; no
    fake implementation. Deterministic decoding would require pinned
    model + tokenizer + preprocessing + numerics — none is bundled, so
    encode/decode refuse rather than simulate."""
    enabled = False

    def status(self):
        return {"technology": "neural arithmetic coding (LMCompress/FineZip "
                              "class)", "status": "experimental_unavailable",
                "enabled": False,
                "requirements": ["pinned model version", "pinned tokenizer",
                                 "pinned preprocessing",
                                 "deterministic numerics",
                                 "lifecycle cost < zstd/lzma saving"],
                "fallback": "lzma/zstd archival profiles (measured)"}

    def encode(self, data: bytes):
        raise ValidationError("neural archival disabled: no pinned model/"
                              "tokenizer bundled; use ARCHIVAL profile")

    def decode(self, data: bytes):
        raise ValidationError("neural archival decoder unavailable")
