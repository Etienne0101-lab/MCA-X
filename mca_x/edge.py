"""Lightweight Android-edge client (target: Galaxy S24 FE, Exynos 2400e,
ARM64, 8 GB RAM — runtime-detect actual capabilities on device).

Runs local SQLite memory + offline retrieval + local validation with the
same zero-dependency core; syncs to the backend API when online and
degrades gracefully offline. The full database/tensor stack stays on the
backend. Local LLM inference on device is via a llama.cpp ARM64 build
(KleidiAI) behind the same OpenAI-compatible adapter — see
docs/ANDROID_EDGE.md. This module does not bundle a model.
"""
from __future__ import annotations
import json, os, platform, urllib.request
from . import retrieval
from .store import Store

class EdgeClient:
    def __init__(self, db_path: str = "mca_x_edge.db", backend_url: str | None = None,
                 api_key: str | None = None, tenant: str = "default"):
        self.store = Store(db_path)
        self.store.seed_domains(tenant)
        self.backend_url = (backend_url or os.environ.get("MCA_X_BACKEND_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("MCA_X_API_KEY", "")
        self.tenant = tenant
    def capabilities(self) -> dict:
        return {"machine": platform.machine(), "system": platform.system(),
                "python": platform.python_version(),
                "local_memory": True, "offline_retrieval": True, "local_validation": True,
                "backend_configured": bool(self.backend_url),
                "note": "Detect RAM/SoC on device; 8 GB device RAM != 8 GB available to a model."}
    def remember(self, record: dict):
        return self.store.create_record(record, tenant=self.tenant, actor="edge")
    def recall(self, query: str, top_k: int = 5):
        return retrieval.search(self.store, query, tenant=self.tenant, top_k=top_k)
    def sync(self, limit: int = 100) -> dict:
        """Push local records to backend; offline -> queued, no data loss."""
        if not self.backend_url:
            return {"synced": 0, "queued": len(self.store.list_records(self.tenant)),
                    "status": "offline (no backend configured); records retained locally"}
        synced, errors = 0, []
        for rec in self.store.list_records(self.tenant)[:limit]:
            payload = {k: rec[k] for k in ("record_id","domain_id","record_type","content",
                       "entity_ids","epistemic_status","confidence","provenance",
                       "attributes","relationships","dimensions","schema_version",
                       "acl","layer","importance","valid_from","valid_until",
                       "archived","superseded_by","created_at")
                       if k in rec}
            # metadata-carrying vectors sync verbatim (envelope byte-for-byte)
            payload["embeddings"] = [
                {"record_id": row["record_id"], "space": row["space"],
                 "vector": row["vector"],
                 "metadata_envelope": row["metadata_envelope"],
                 "metadata_hash": row["metadata_hash"]}
                for space_id in ("euclidean-hash-v1", "poincare-hash-v1")
                for row in self.store.embedding_rows(
                    self.tenant, space_id, include_archived=True)
                if row["record_id"] == rec["record_id"]]
            req = urllib.request.Request(self.backend_url + "/api/v1/memory/records",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         **({"X-API-Key": self.api_key} if self.api_key else {})})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status in (200, 201): synced += 1
            except Exception as e:
                errors.append(str(e)[:160]); break
        return {"synced": synced, "errors": errors,
                "status": "ok" if not errors else "partial; remainder retained locally"}
