"""MXMF MemoryObject schema (MXMF-1).

Extends the v0.3.0 MetadataEnvelope (mca_x/envelope.py) — epistemic /
temporal / provenance metadata is carried, never duplicated or stripped —
and adds fabric concerns: fidelity, canonical/derivative status,
compression, storage tier/segment, access statistics, retention.
"""
from __future__ import annotations
import copy
from .. import envelope as env_mod
from ..util import ValidationError, canonical_json, new_id, now_iso, sha256_hex
from .codecs import FIDELITIES

OBJECT_SCHEMA_VERSION = "1.0"
MEMORY_TYPES = ("semantic", "episodic", "procedural", "working", "record",
                "vector_derivative", "summary_derivative", "model_artifact",
                "kv_cache", "telemetry", "trace", "archive")
RETENTION_POLICIES = ("permanent", "standard", "ephemeral", "legal_hold")
TIERS = ("T0", "T1", "T2", "T3", "T4")


def build_object(data: bytes, *, tenant_id="default", domain_id=None,
                 memory_type="semantic", fidelity="exact", canonical=True,
                 importance=0.5, retention="standard", envelope=None,
                 record_id=None, entity_ids=None, provenance=None,
                 epistemic_status="UNKNOWN", confidence=None,
                 valid_from=None, valid_until=None, security_class="internal",
                 derived_from=None, created_at=None) -> dict:
    if fidelity not in FIDELITIES:
        raise ValidationError(f"fidelity must be one of {FIDELITIES}")
    if retention not in RETENTION_POLICIES:
        raise ValidationError(f"retention must be one of {RETENTION_POLICIES}")
    if memory_type not in MEMORY_TYPES:
        raise ValidationError(f"memory_type must be one of {MEMORY_TYPES}")
    if not canonical and fidelity == "exact" and derived_from is None:
        raise ValidationError("non-canonical derivative must name derived_from")
    obj_id = new_id("mxmf_")
    if envelope is None:
        envelope = env_mod.build_generic_envelope(
            kind="mxmf_object", object_id=record_id or obj_id,
            tenant_id=tenant_id, domain_id=domain_id,
            epistemic_status=epistemic_status, confidence=confidence,
            provenance=provenance or {}, valid_from=valid_from,
            valid_until=valid_until, entity_ids=entity_ids or [],
            record_type=memory_type, importance=importance,
            content=data.decode("utf-8", "replace")[:4096],
            created_at=created_at or now_iso())
    obj = {
        "object_id": obj_id,
        "schema_version": OBJECT_SCHEMA_VERSION,
        "tenant_id": tenant_id,
        "domain_id": domain_id or envelope.get("domain_id"),
        "memory_type": memory_type,
        "record_id": record_id or envelope.get("record_id"),
        "entity_ids": list(entity_ids or envelope.get("entity_ids") or []),
        "importance": float(importance),
        "access_count": 0,
        "access_frequency": 0.0,
        "last_accessed": None,
        "retention_policy": retention,
        "fidelity_requirement": fidelity,
        "canonical_object": bool(canonical),
        "derived_from": derived_from,
        "security_class": security_class,
        "compression": None,   # filled by fabric on store
        "storage": {"tier": "T1", "segment_id": None, "offset": 0,
                    "length": len(data), "encrypted": False},
        "integrity": {"algorithm": "sha256",
                      "content_hash": sha256_hex(data),
                      "verified": True},
        "envelope": envelope,
        "created_at": created_at or now_iso(),
        "updated_at": now_iso(),
    }
    obj["object_hash"] = object_hash(obj)
    return obj


def object_hash(obj: dict) -> str:
    body = {k: v for k, v in obj.items() if k != "object_hash"}
    return sha256_hex(canonical_json(body))


def validate_object(obj: dict) -> list[str]:
    errors = []
    for f in ("object_id", "schema_version", "tenant_id", "memory_type",
              "fidelity_requirement", "canonical_object", "storage",
              "integrity", "envelope"):
        if f not in obj:
            errors.append(f"missing field: {f}")
    if obj.get("fidelity_requirement") not in FIDELITIES:
        errors.append("invalid fidelity_requirement")
    if (obj.get("storage") or {}).get("tier") not in TIERS:
        errors.append("invalid storage tier")
    comp = obj.get("compression") or {}
    if comp.get("lossy") and obj.get("fidelity_requirement") == "exact":
        errors.append("lossy compression on exact-fidelity object")
    if comp.get("lossy") and obj.get("canonical_object"):
        errors.append("canonical object stored lossily (derivatives only)")
    errors += [f"envelope: {e}" for e in
               env_mod.verify_envelope(obj.get("envelope") or {})]
    if obj.get("object_hash") != object_hash(obj):
        errors.append("object_hash mismatch (tampered metadata)")
    return errors


def with_access(obj: dict) -> dict:
    out = copy.deepcopy(obj)
    out["access_count"] = int(out.get("access_count", 0)) + 1
    out["last_accessed"] = now_iso()
    out["updated_at"] = out["last_accessed"]
    out["object_hash"] = object_hash(out)
    return out
