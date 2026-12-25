"""MetadataEnvelope (v0.3.0): the canonical epistemic / temporal /
provenance envelope carried by EVERY representation MCA-X stores —
Euclidean and Poincaré vectors, tensor entries, HDC/VSA bindings, and
hypergraph entity/hyperedge responses.

Before v0.3.0 a vector was a bare {space, vector} blob and metadata lived
only on the record row, so vector search had to join back to records to
know whether a hit was contradicted, expired, or sourced. Now the vector
row itself carries the full envelope plus denormalized filter columns, and
search filters/reranks/cites from the carried metadata alone.

Integrity: `metadata_hash` is SHA-256 over the canonical JSON of the
envelope without the hash field. `content_hash` binds the envelope to the
exact record content it was embedded from and `record_version` to the
record version; a mismatch against the record (or a failed metadata_hash)
marks the vector stale — excluded from search and flagged, never silently
served. Provenance derivation is append-only: consolidation/compression
append derivation entries, they never strip provenance.
"""
from __future__ import annotations
import copy
from .util import canonical_json, now_iso, sha256_hex

ENVELOPE_SCHEMA_VERSION = "1.0"

# Fields every envelope carries, explicitly (null when unknown) so that
# "metadata completeness" is a schema property, not an accident of data.
ENVELOPE_FIELDS = (
    "envelope_schema_version", "kind", "record_id", "tenant_id", "domain_id",
    "entity_ids", "record_type", "epistemic_status", "confidence", "temporal",
    "provenance", "relationships", "abstraction", "memory_layer",
    "importance", "acl", "schema_version", "record_version", "content_hash",
    "archived", "created_at", "updated_at", "embedding_space", "metadata_hash",
)
TEMPORAL_FIELDS = ("valid_from", "valid_until", "recorded_at", "superseded_by")
PROVENANCE_FIELDS = ("source_id", "source_type", "source_uri", "author",
                     "retrieved_at", "derivation")


def content_hash(content: str) -> str:
    return sha256_hex(content or "")


def _normalize_provenance(prov: dict | None) -> dict:
    prov = dict(prov or {})
    out = {
        "source_id": prov.pop("source_id", None) or prov.pop("source", None),
        "source_type": prov.pop("source_type", None),
        "source_uri": prov.pop("source_uri", None) or prov.pop("uri", None)
                      or prov.pop("url", None),
        "author": prov.pop("author", None),
        "retrieved_at": prov.pop("retrieved_at", None),
        "derivation": list(prov.pop("derivation", None) or []),
    }
    out.update(prov)  # preserve any extra provenance keys verbatim
    return out


def _abstraction_level(record: dict):
    dims = record.get("dimensions") or {}
    ab = dims.get("abstraction", (record.get("attributes") or {}).get("abstraction", "instance"))
    if isinstance(ab, dict):
        return ab.get("level", "instance")
    return ab


def build_envelope(record: dict, space: dict, kind: str = "record_embedding",
                   derivation_event: dict | None = None) -> dict:
    """Canonical envelope for a memory record in a given embedding space."""
    prov = _normalize_provenance(record.get("provenance"))
    if derivation_event:
        prov["derivation"] = prov["derivation"] + [derivation_event]
    attrs = record.get("attributes") or {}
    env = {
        "envelope_schema_version": ENVELOPE_SCHEMA_VERSION,
        "kind": kind,
        "record_id": record.get("record_id"),
        "tenant_id": record.get("tenant_id", "default"),
        "domain_id": record.get("domain_id"),
        "entity_ids": list(record.get("entity_ids") or []),
        "record_type": record.get("record_type"),
        "epistemic_status": record.get("epistemic_status", "UNKNOWN"),
        "confidence": record.get("confidence"),
        "temporal": {
            "valid_from": record.get("valid_from"),
            "valid_until": record.get("valid_until"),
            "recorded_at": record.get("created_at"),
            "superseded_by": record.get("superseded_by") or attrs.get("superseded_by"),
        },
        "provenance": prov,
        "relationships": copy.deepcopy(record.get("relationships") or []),
        "abstraction": _abstraction_level(record),
        "memory_layer": record.get("layer", 3),
        "importance": record.get("importance", 0.5),
        "acl": copy.deepcopy(record.get("acl") or {}),
        "schema_version": str(record.get("schema_version", "1.0")),
        "record_version": record.get("version", 1),
        "content_hash": content_hash(record.get("content", "")),
        "archived": bool(record.get("archived")),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "embedding_space": {
            "space_id": space.get("space_id"), "geometry": space.get("geometry"),
            "model": space.get("model"), "version": str(space.get("version", "1")),
            "dim": space.get("dim"),
        },
    }
    env["metadata_hash"] = metadata_hash(env)
    return env


def build_generic_envelope(kind: str, object_id: str, tenant_id: str = "default",
                           domain_id=None, epistemic_status: str = "UNKNOWN",
                           confidence=None, provenance: dict | None = None,
                           valid_from=None, valid_until=None, recorded_at=None,
                           superseded_by=None, entity_ids=None, record_type=None,
                           relationships=None, abstraction="instance",
                           memory_layer=3, importance=0.5, acl=None,
                           schema_version="1.0", record_version=1,
                           content: str = "", archived=False,
                           created_at=None, updated_at=None,
                           space: dict | None = None,
                           derivation_event: dict | None = None) -> dict:
    """Same canonical schema for tensors / HDC bindings / hypergraph objects."""
    record = {
        "record_id": object_id, "tenant_id": tenant_id, "domain_id": domain_id,
        "entity_ids": entity_ids or [], "record_type": record_type or kind,
        "epistemic_status": epistemic_status, "confidence": confidence,
        "valid_from": valid_from, "valid_until": valid_until,
        "superseded_by": superseded_by, "provenance": provenance or {},
        "relationships": relationships or [],
        "dimensions": {"abstraction": abstraction},
        "layer": memory_layer, "importance": importance, "acl": acl or {},
        "schema_version": schema_version, "version": record_version,
        "content": content, "archived": archived,
        "created_at": created_at or recorded_at, "updated_at": updated_at,
    }
    return build_envelope(record, space or {}, kind=kind,
                          derivation_event=derivation_event)


def metadata_hash(env: dict) -> str:
    body = {k: v for k, v in env.items() if k != "metadata_hash"}
    return sha256_hex(canonical_json(body))


def verify_envelope(env: dict) -> list[str]:
    """Return integrity/schema errors ([] = valid). Detects tampering."""
    errors = []
    if not isinstance(env, dict):
        return ["envelope is not an object"]
    for f in ENVELOPE_FIELDS:
        if f not in env:
            errors.append(f"missing field: {f}")
    temporal = env.get("temporal") or {}
    for f in TEMPORAL_FIELDS:
        if f not in temporal:
            errors.append(f"missing temporal field: {f}")
    prov = env.get("provenance") or {}
    for f in PROVENANCE_FIELDS:
        if f not in prov:
            errors.append(f"missing provenance field: {f}")
    if env.get("metadata_hash") != metadata_hash(env):
        errors.append("metadata_hash mismatch (tampered or stale envelope)")
    return errors


def is_complete(env: dict | None) -> bool:
    """Hit carries epistemic + temporal + provenance metadata (schema-level:
    fields present, nulls explicit). Source presence is reported separately
    via provenance.source_id — an unsourced record is still honestly
    labelled unsourced by its envelope rather than silently bare."""
    if not env:
        return False
    return (bool(env.get("epistemic_status"))
            and all(f in (env.get("temporal") or {}) for f in TEMPORAL_FIELDS)
            and all(f in (env.get("provenance") or {}) for f in PROVENANCE_FIELDS)
            and not verify_envelope(env))


def with_derivation(env: dict, event: dict) -> dict:
    """Append a derivation event (consolidation/compression/supersede/...).
    Provenance is append-only; returns a re-hashed copy."""
    out = copy.deepcopy(env)
    prov = out.setdefault("provenance", {})
    prov["derivation"] = list(prov.get("derivation") or []) + [
        {"at": now_iso(), **event}]
    out["metadata_hash"] = metadata_hash(out)
    return out


def citation(env: dict) -> dict:
    prov = env.get("provenance") or {}
    temporal = env.get("temporal") or {}
    return {"record_id": env.get("record_id"), "source_id": prov.get("source_id"),
            "source_type": prov.get("source_type"), "source_uri": prov.get("source_uri"),
            "domain_id": env.get("domain_id"),
            "epistemic_status": env.get("epistemic_status"),
            "valid_from": temporal.get("valid_from"),
            "valid_until": temporal.get("valid_until"),
            "metadata_hash": env.get("metadata_hash")}
