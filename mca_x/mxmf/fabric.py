"""MXMF core: unified memory access over tiered, content-addressable,
selectively-decompressed segments (MXMF-5/8/11 + integrity/recovery).

Storage: additive mxmf_* tables in the MCA-X database on BOTH backends
(SQLite single-node profile with filesystem content-addressable segments
when the DB is a file; Postgres+pgvector profile with BYTEA segments,
migration 003/004) behind one dialect adapter — same fabric logic,
same API, parity-tested. Rollback = drop mxmf_* tables; canonical
MCA-X records are never touched. Tenant isolation: segment ids are
tenant-scoped hashes; the immune-memory dictionary (v0.11.0) is
tenant-isolated, versioned, and never shared across tenants.

Selective retrieval: manifest search reads metadata only; get() reads
and decodes exactly one segment (read counters prove it in tests).
"""
from __future__ import annotations
import hashlib, json, os, threading, time
from collections import OrderedDict
from .. import envelope as env_mod
from ..util import (NotFoundError, ValidationError, canonical_json, new_id,
                    now_iso, sha256_hex)
from . import acmm, codecs
from .objects import build_object, object_hash, validate_object

SCHEMA = """
CREATE TABLE IF NOT EXISTS mxmf_objects(
  object_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT,
  memory_type TEXT, record_id TEXT, tier TEXT, fidelity TEXT,
  canonical INTEGER, content_hash TEXT, segment_id TEXT,
  priority REAL, metadata TEXT, created_at TEXT, updated_at TEXT,
  epistemic_status TEXT, valid_from TEXT, valid_until TEXT);
CREATE INDEX IF NOT EXISTS idx_mxmf_obj ON mxmf_objects(tenant_id, domain_id, tier);
CREATE INDEX IF NOT EXISTS idx_mxmf_hash ON mxmf_objects(tenant_id, content_hash);
CREATE INDEX IF NOT EXISTS idx_mxmf_epistemic ON mxmf_objects(tenant_id, epistemic_status, memory_type);
CREATE INDEX IF NOT EXISTS idx_mxmf_temporal ON mxmf_objects(tenant_id, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_mxmf_priority ON mxmf_objects(tenant_id, priority DESC);
CREATE TABLE IF NOT EXISTS mxmf_object_entities(
  object_id TEXT, tenant_id TEXT, entity_id TEXT,
  PRIMARY KEY(object_id, entity_id));
CREATE INDEX IF NOT EXISTS idx_mxmf_entities ON mxmf_object_entities(tenant_id, entity_id);
CREATE TABLE IF NOT EXISTS mxmf_segments(
  segment_id TEXT PRIMARY KEY, tenant_id TEXT, codec TEXT, codec_version TEXT,
  profile TEXT, lossy INTEGER, params TEXT, raw_len INTEGER, stored_len INTEGER,
  refcount INTEGER DEFAULT 1, encrypted INTEGER DEFAULT 0,
  location TEXT, blob BLOB, created_at TEXT);
CREATE TABLE IF NOT EXISTS mxmf_access(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, object_id TEXT,
  domain_id TEXT, action TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS mxmf_audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, actor TEXT,
  action TEXT, detail TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS mxmf_counters(
  tenant_id TEXT, name TEXT, value REAL DEFAULT 0,
  PRIMARY KEY(tenant_id, name));
CREATE TABLE IF NOT EXISTS mxmf_predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, context_domain TEXT,
  object_id TEXT, hit INTEGER DEFAULT 0, ts TEXT);
CREATE TABLE IF NOT EXISTS mxmf_dictionaries(
  tenant_id TEXT, dictionary_id TEXT, version INTEGER,
  content_hash TEXT, size INTEGER, blob BLOB,
  fitness_bits_saved REAL DEFAULT 0, metadata TEXT, created_at TEXT,
  PRIMARY KEY(tenant_id, dictionary_id, version));
CREATE TABLE IF NOT EXISTS mxmf_dictionary_entries(
  tenant_id TEXT, dictionary_id TEXT, version INTEGER, entry_id TEXT,
  substring_hash TEXT, length INTEGER, occurrences INTEGER,
  fitness_bits_saved REAL DEFAULT 0, source_object_ids TEXT,
  epistemic_statuses TEXT, created_at TEXT,
  PRIMARY KEY(tenant_id, dictionary_id, version, entry_id));
CREATE TABLE IF NOT EXISTS mxmf_artifacts(
  artifact_id TEXT PRIMARY KEY, tenant_id TEXT, name TEXT, version TEXT,
  base_version TEXT, content_hash TEXT, size INTEGER, manifest TEXT,
  provenance TEXT, licence TEXT, created_at TEXT,
  UNIQUE(tenant_id, name, version));
"""

TIER_CODEC = {  # (data_type-agnostic default per tier; policy still applies)
    "T1": ("zlib", {"level": 1}), "T2": (None, {}),
    # T3 cold: unified v9 (encode >> lzma6, ratio >= basement on
    # SciFact / parity docs); T4 deep archive stays lzma9 per
    # superiority gate (v0.12.0 ranking, docs/BENCHMARKS.md).
    "T3": ("neural-arith", {"mode": "unified"}),
    "T4": ("lzma", {"preset": 9}),
}


def _loads(value):
    """JSON column value: TEXT on SQLite, already-parsed on Postgres."""
    if value is None:
        return None
    return value if isinstance(value, (dict, list)) else json.loads(value)


class _DbAdapter:
    """One fabric logic, two SQL dialects. Translates ? placeholders to
    %s for Postgres; everything else (upserts, CASE, LIKE) is written in
    the common subset. Rows are dict-like on both backends."""

    def __init__(self, conn, dialect):
        self._conn = conn
        self.dialect = dialect

    def execute(self, sql, args=()):
        if self.dialect == "postgres":
            sql = sql.replace("?", "%s")
        return self._conn.execute(sql, tuple(args))

    def executescript(self, script):
        return self._conn.executescript(script)

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()


class MemoryFabric:
    def __init__(self, store, segment_root=None, profile="BALANCED",
                 t0_capacity=128, encrypt=False, weights=None,
                 domain_overrides=None):
        if not hasattr(store, "conn"):
            raise ValidationError("MXMF requires a store with a DB connection")
        self.store = store
        self.backend = ("postgres" if str(getattr(store, "backend_name", ""))
                        .startswith("postgres") else "sqlite")
        self.conn = _DbAdapter(store.conn, self.backend)
        self.profile = profile
        self.weights = weights
        self.domain_overrides = domain_overrides
        self.encrypt = encrypt
        self._fernet = None
        if encrypt:
            self._fernet = self._load_fernet()  # fail-closed
        if self.backend == "postgres":
            segment_root = None  # segments are BYTEA rows on Postgres
        elif segment_root is None and getattr(store, "path", ":memory:") != ":memory:":
            segment_root = os.path.abspath(store.path) + ".mxmf-segments"
        self.segment_root = segment_root
        if segment_root:
            os.makedirs(segment_root, exist_ok=True)
        self._t0 = OrderedDict()
        self.t0_capacity = t0_capacity
        self.segment_reads = {}   # segment_id -> reads (selectivity proof)
        self._lock = threading.RLock()
        self.predictive_enabled = True
        self.prediction_budget = 8
        with self._lock:
            if self.backend == "postgres":
                from ..pgstore import apply_migrations
                apply_migrations(store.database_url)
            else:
                self.conn.executescript(SCHEMA)
                self._migrate_sqlite()
            self._backfill_index_columns()
            self.conn.commit()

    def _bool(self, value):
        return bool(value) if self.backend == "postgres" else (1 if value else 0)

    def _migrate_sqlite(self):
        cols = {r["name"] for r in
                self.conn.execute("PRAGMA table_info(mxmf_objects)")}
        for col in ("epistemic_status", "valid_from", "valid_until"):
            if col not in cols:
                self.conn.execute(
                    f"ALTER TABLE mxmf_objects ADD COLUMN {col} TEXT")
        self.conn.executescript(
            "CREATE INDEX IF NOT EXISTS idx_mxmf_epistemic ON "
            "mxmf_objects(tenant_id, epistemic_status, memory_type);"
            "CREATE INDEX IF NOT EXISTS idx_mxmf_temporal ON "
            "mxmf_objects(tenant_id, valid_from, valid_until);"
            "CREATE INDEX IF NOT EXISTS idx_mxmf_priority ON "
            "mxmf_objects(tenant_id, priority DESC);"
            "CREATE TABLE IF NOT EXISTS mxmf_object_entities("
            "object_id TEXT, tenant_id TEXT, entity_id TEXT, "
            "PRIMARY KEY(object_id, entity_id));"
            "CREATE INDEX IF NOT EXISTS idx_mxmf_entities ON "
            "mxmf_object_entities(tenant_id, entity_id);")

    def _backfill_index_columns(self):
        """Denormalized manifest columns for pre-v0.5 objects (both
        backends, idempotent)."""
        rows = self.conn.execute(
            "SELECT object_id, tenant_id, metadata FROM mxmf_objects "
            "WHERE epistemic_status IS NULL").fetchall()
        for r in rows:
            obj = _loads(r["metadata"]) or {}
            env = obj.get("envelope") or {}
            temporal = env.get("temporal") or {}
            self.conn.execute(
                "UPDATE mxmf_objects SET epistemic_status=?, valid_from=?, "
                "valid_until=? WHERE object_id=?",
                (env.get("epistemic_status"), temporal.get("valid_from"),
                 temporal.get("valid_until"), r["object_id"]))
            for entity_id in obj.get("entity_ids") or []:
                self.conn.execute(
                    "INSERT INTO mxmf_object_entities VALUES(?,?,?) "
                    "ON CONFLICT(object_id, entity_id) DO NOTHING",
                    (r["object_id"], r["tenant_id"], entity_id))

    # ---------------------------------------------------------- encryption
    @staticmethod
    def _load_fernet():
        key = os.environ.get("MXMF_ENCRYPTION_KEY", "")
        if not key:
            raise ValidationError(
                "encryption requested but MXMF_ENCRYPTION_KEY is not set "
                "(fail-closed; generate a Fernet key and set it in env)")
        try:
            from cryptography.fernet import Fernet
        except ImportError:
            raise ValidationError(
                "encryption requested but 'cryptography' extra is not "
                "installed: pip install 'mca-x[encryption]' (fail-closed; "
                "MXMF never rolls custom crypto)")
        return Fernet(key.encode())

    # ------------------------------------------------------------- helpers
    def _counter(self, tenant, name, delta=1.0):
        self.conn.execute(
            "INSERT INTO mxmf_counters VALUES(?,?,?) ON CONFLICT(tenant_id,name) "
            "DO UPDATE SET value=mxmf_counters.value+excluded.value", (tenant, name, delta))

    def _audit(self, tenant, actor, action, detail):
        self.conn.execute("INSERT INTO mxmf_audit(tenant_id,actor,action,detail,ts) "
                          "VALUES(?,?,?,?,?)",
                          (tenant, actor, action, canonical_json(detail), now_iso()))

    def _segment_path(self, tenant, segment_id):
        return os.path.join(self.segment_root, tenant, segment_id[:2],
                            segment_id)

    def _write_segment(self, tenant, encoded, meta):
        # tenant-scoped id: identical bytes in another tenant never share
        # a segment or a compression context (no cross-tenant leakage)
        segment_id = sha256_hex(tenant + "\0" + sha256_hex(encoded))
        row = self.conn.execute(
            "SELECT segment_id FROM mxmf_segments WHERE segment_id=?",
            (segment_id,)).fetchone()
        if row:
            self.conn.execute("UPDATE mxmf_segments SET refcount=refcount+1 "
                              "WHERE segment_id=?", (segment_id,))
            return segment_id, True
        stored = encoded
        encrypted = 0
        if self.encrypt:  # compress-then-encrypt, per-object segment
            stored = self._fernet.encrypt(encoded); encrypted = 1
        location, blob = None, None
        if self.segment_root:
            location = self._segment_path(tenant, segment_id)
            os.makedirs(os.path.dirname(location), exist_ok=True)
            tmp = location + ".tmp"
            with open(tmp, "wb") as f:
                f.write(stored)
            os.replace(tmp, location)
        else:
            blob = stored
        self.conn.execute(
            "INSERT INTO mxmf_segments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (segment_id, tenant, meta["codec"], meta["codec_version"],
             meta["profile"], self._bool(meta["lossy"]),
             canonical_json(meta["params"]), meta["raw_len"],
             len(stored), 1, self._bool(encrypted), location, blob, now_iso()))
        return segment_id, False

    def _read_segment(self, segment_id, tenant):
        row = self.conn.execute(
            "SELECT * FROM mxmf_segments WHERE segment_id=? AND tenant_id=?",
            (segment_id, tenant)).fetchone()
        if not row:
            raise NotFoundError(f"segment {segment_id} not found for tenant")
        self.segment_reads[segment_id] = self.segment_reads.get(segment_id, 0) + 1
        self._counter(tenant, "segment_reads")
        if row["location"]:
            with open(row["location"], "rb") as f:
                stored = f.read()
        else:
            stored = bytes(row["blob"])
        if row["encrypted"]:
            fernet = self._fernet or self._load_fernet()
            stored = fernet.decrypt(stored)
        meta = {"codec": row["codec"], "codec_version": row["codec_version"],
                "profile": row["profile"], "lossy": bool(row["lossy"]),
                "params": _loads(row["params"]) or {}}
        params = meta["params"]
        if params.get("dictionary_id"):
            # immune-memory segment: fetch the identical tenant
            # dictionary version; missing/mismatched = refusal,
            # never silent wrong decode
            entry = self.get_dictionary(
                tenant, params["dictionary_id"],
                params.get("dictionary_version"))
            if entry is None:
                raise ValidationError(
                    "mxmf: segment requires immune dictionary "
                    f"{params['dictionary_id']} "
                    f"v{params.get('dictionary_version')} for this "
                    "tenant; not found (refused, never silently wrong)")
            params = {**params, "_dictionary_bytes": entry["bytes"]}
            meta = {**meta, "params": params}
        return codecs.decode_with_meta(stored, meta), meta

    def _release_segment(self, segment_id):
        row = self.conn.execute(
            "SELECT refcount, location FROM mxmf_segments WHERE segment_id=?",
            (segment_id,)).fetchone()
        if not row:
            return
        if row["refcount"] <= 1:
            self.conn.execute("DELETE FROM mxmf_segments WHERE segment_id=?",
                              (segment_id,))
            if row["location"] and os.path.exists(row["location"]):
                os.remove(row["location"])
        else:
            self.conn.execute("UPDATE mxmf_segments SET refcount=refcount-1 "
                              "WHERE segment_id=?", (segment_id,))

    # ----------------------------------------------------------------- put
    def put(self, data: bytes, *, tenant="default", actor="system",
            data_type="bytes", codec=None, tier=None,
            use_dictionary=None, **obj_kwargs) -> dict:
        if not isinstance(data, (bytes, bytearray)):
            raise ValidationError("MXMF put expects bytes")
        data = bytes(data)
        obj = build_object(data, tenant_id=tenant, **obj_kwargs)
        score = acmm.priority(obj, self.weights, self.domain_overrides)
        tier = tier or acmm.assign_tier(obj, score["score"], self.profile)
        if tier == "T0":
            tier = "T1"  # T0 is a cache overlay; persistent tier is >= T1
        if use_dictionary is None:
            # Profile default (v0.12.0): immune dictionary on for
            # fabric profiles; actual-size choice prevents
            # single-object regression. Only plain bytes objects.
            use_dictionary = bool(
                codecs.PROFILES.get(self.profile, {}).get("dictionary")
                and data_type == "bytes" and codec is None
                and tier in ("T2", "T3"))
        if use_dictionary:
            encoded, meta = self._encode_with_dictionary(
                data, tenant, obj["fidelity_requirement"])
        else:
            encoded, meta = self._encode_for_tier(
                data, tier, data_type, obj["fidelity_requirement"], codec)
        with self._lock:
            segment_id, deduped = self._write_segment(tenant, encoded, meta)
            obj["compression"] = meta
            obj["storage"] = {"tier": tier, "segment_id": segment_id,
                              "offset": 0, "length": len(data),
                              "encrypted": bool(self.encrypt)}
            obj["priority"] = score
            obj["object_hash"] = object_hash(obj)
            errors = validate_object(obj)
            if errors:
                raise ValidationError(f"invalid memory object: {errors}")
            env = obj.get("envelope") or {}
            temporal = env.get("temporal") or {}
            self.conn.execute(
                "INSERT INTO mxmf_objects(object_id,tenant_id,domain_id,"
                "memory_type,record_id,tier,fidelity,canonical,content_hash,"
                "segment_id,priority,metadata,created_at,updated_at,"
                "epistemic_status,valid_from,valid_until) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (obj["object_id"], tenant, obj["domain_id"], obj["memory_type"],
                 obj["record_id"], tier, obj["fidelity_requirement"],
                 self._bool(obj["canonical_object"]),
                 obj["integrity"]["content_hash"], segment_id,
                 score["score"], canonical_json(obj), obj["created_at"],
                 obj["updated_at"], env.get("epistemic_status"),
                 temporal.get("valid_from"), temporal.get("valid_until")))
            for entity_id in obj.get("entity_ids") or []:
                self.conn.execute(
                    "INSERT INTO mxmf_object_entities VALUES(?,?,?) "
                    "ON CONFLICT(object_id, entity_id) DO NOTHING",
                    (obj["object_id"], tenant, entity_id))
            self._counter(tenant, "objects_put")
            if deduped:
                self._counter(tenant, "exact_dedup_hits")
            self._audit(tenant, actor, "put", {"object_id": obj["object_id"],
                                               "tier": tier, "codec": meta["codec"]})
            self.conn.commit()
        return obj

    def _encode_for_tier(self, data, tier, data_type, fidelity, codec=None):
        if codec:
            return codecs.encode_with_policy(data, data_type, fidelity,
                                             self.profile, requested=codec)
        tier_codec, params = TIER_CODEC.get(tier, (None, {}))
        if tier_codec == "neural-arith" and not \
                codecs.REGISTRY["neural-arith"].available():
            tier_codec, params = "lzma", {"preset": 6}
        if tier_codec and data_type == "bytes":
            return codecs.encode_with_policy(data, data_type, fidelity,
                                             self.profile,
                                             requested=tier_codec,
                                             params=params)
        return codecs.encode_with_policy(data, data_type, fidelity, self.profile)

    # ----------------------------------------------------------------- get
    def _row(self, object_id, tenant):
        row = self.conn.execute(
            "SELECT * FROM mxmf_objects WHERE object_id=? AND tenant_id=?",
            (object_id, tenant)).fetchone()
        if not row:
            raise NotFoundError(f"mxmf object {object_id} not found")
        return row

    def get_metadata(self, object_id, tenant="default") -> dict:
        return _loads(self._row(object_id, tenant)["metadata"])

    def get(self, object_id, tenant="default", actor="system") -> dict:
        """Selective retrieval: decode exactly this object's segment,
        verify integrity, return data + provenance envelope."""
        with self._lock:
            cache_key = (tenant, object_id)
            if cache_key in self._t0:
                self._t0.move_to_end(cache_key)
                self._counter(tenant, "t0_hits")
                self.conn.commit()
                return self._t0[cache_key]
            row = self._row(object_id, tenant)
            obj = _loads(row["metadata"])
            started = time.perf_counter()
            data, meta = self._read_segment(row["segment_id"], tenant)
            if sha256_hex(data) != obj["integrity"]["content_hash"]:
                self._counter(tenant, "integrity_failures")
                self.conn.commit()
                raise ValidationError(
                    f"integrity failure for {object_id}: content hash "
                    "mismatch (corrupted segment; canonical record, if "
                    "any, is untouched)")
            obj = dict(obj)
            obj["access_count"] = int(obj.get("access_count", 0)) + 1
            obj["last_accessed"] = now_iso()
            obj["object_hash"] = object_hash(obj)
            self.conn.execute(
                "UPDATE mxmf_objects SET metadata=?, updated_at=? WHERE object_id=?",
                (canonical_json(obj), obj["last_accessed"], object_id))
            self.conn.execute(
                "INSERT INTO mxmf_access(tenant_id,object_id,domain_id,action,ts) "
                "VALUES(?,?,?,?,?)",
                (tenant, object_id, obj.get("domain_id"), "get", now_iso()))
            self.conn.execute(
                "UPDATE mxmf_predictions SET hit=? WHERE tenant_id=? AND "
                "object_id=? AND hit=?",
                (self._bool(True), tenant, object_id, self._bool(False)))
            self._counter(tenant, "objects_retrieved")
            self._counter(tenant, "retrieval_latency_ms_total",
                          (time.perf_counter() - started) * 1000)
            self.conn.commit()
            result = {"object": obj, "data": data,
                      "provenance": (obj["envelope"].get("provenance") or {}),
                      "citation": env_mod.citation(obj["envelope"]),
                      "tier": row["tier"], "codec": meta["codec"]}
            if row["tier"] in ("T1", "T2"):
                self._t0[cache_key] = result
                while len(self._t0) > self.t0_capacity:
                    self._t0.popitem(last=False)
            return result

    def list_objects(self, tenant="default", tier=None, domain_id=None,
                     limit=200):
        q = "SELECT metadata FROM mxmf_objects WHERE tenant_id=?"
        args = [tenant]
        if tier:
            q += " AND tier=?"; args.append(tier)
        if domain_id:
            q += " AND domain_id=?"; args.append(domain_id)
        q += " ORDER BY priority DESC LIMIT ?"; args.append(int(limit))
        return [_loads(r["metadata"])
                for r in self.conn.execute(q, args).fetchall()]

    def search_manifest(self, tenant="default", domain_id=None, entity_id=None,
                        epistemic_status=None, memory_type=None, text=None,
                        as_of=None, limit=50):
        """MMI manifest search: SQL filters on indexed denormalized
        columns, metadata only, zero segment decompression. Exact same
        semantics as the v0.4 in-Python filter (parity-tested)."""
        q = ("SELECT o.metadata FROM mxmf_objects o WHERE o.tenant_id=?")
        args = [tenant]
        if domain_id:
            q += " AND o.domain_id=?"; args.append(domain_id)
        if epistemic_status:
            q += " AND o.epistemic_status=?"; args.append(epistemic_status)
        if memory_type:
            q += " AND o.memory_type=?"; args.append(memory_type)
        if entity_id:
            q += (" AND EXISTS (SELECT 1 FROM mxmf_object_entities e "
                  "WHERE e.object_id=o.object_id AND e.tenant_id=? "
                  "AND e.entity_id=?)")
            args += [tenant, entity_id]
        if as_of:
            # ISO text on sqlite, timestamptz on pg; a date as_of means
            # that day 00:00 on both (valid_from<=as_of<=valid_until)
            cast = "::timestamptz" if self.backend == "postgres" else ""
            q += (f" AND (o.valid_from IS NULL OR o.valid_from<=?{cast})"
                  f" AND (o.valid_until IS NULL OR o.valid_until>=?{cast})")
            args += [str(as_of), str(as_of)]
        if text:
            like = "ILIKE" if self.backend == "postgres" else "LIKE"
            meta = "o.metadata::text" if self.backend == "postgres" else "o.metadata"
            esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            q += f" AND {meta} {like} ? ESCAPE '\\'"
            args.append(f"%{esc}%")
        q += " ORDER BY o.priority DESC LIMIT ?"
        args.append(int(limit))
        return [_loads(r["metadata"])
                for r in self.conn.execute(q, args).fetchall()]

    # ------------------------------------------------------------ tier ops
    def move_tier(self, object_id, tier, tenant="default", actor="system",
                  _fail_after_segment_write=False):
        """Promotion/demotion/archival/restoration/recompression.
        New segment is written first; the object row swaps atomically, so
        an interrupted migration leaves the object readable at its old tier."""
        if tier not in ("T0", "T1", "T2", "T3", "T4"):
            raise ValidationError("tier must be T0..T4")
        with self._lock:
            row = self._row(object_id, tenant)
            obj = _loads(row["metadata"])
            if tier == "T0":  # promote into active cache
                result = self.get(object_id, tenant, actor)
                self._counter(tenant, "promotions"); self.conn.commit()
                return {"object_id": object_id, "tier": "T0",
                        "persistent_tier": row["tier"], "cached": True}
            data, _ = self._read_segment(row["segment_id"], tenant)
            if sha256_hex(data) != obj["integrity"]["content_hash"]:
                raise ValidationError("integrity failure; migration aborted, "
                                      "object unchanged")
            data_type = ("structured_json"
                         if obj["memory_type"] in ("record", "semantic",
                                                   "summary_derivative")
                         and data[:1] in (b"{", b"[") else "bytes")
            encoded, meta = self._encode_for_tier(
                data, tier, data_type, obj["fidelity_requirement"])
            new_segment, _ = self._write_segment(tenant, encoded, meta)
            if _fail_after_segment_write:  # fault-injection hook (tests)
                self.conn.rollback()
                raise ValidationError("simulated interrupted tier migration")
            old_segment = row["segment_id"]
            obj["compression"] = meta
            obj["storage"] = {**obj["storage"], "tier": tier,
                              "segment_id": new_segment}
            obj["envelope"] = env_mod.with_derivation(
                obj["envelope"], {"event": "tier_move", "from": row["tier"],
                                  "to": tier, "codec": meta["codec"]})
            obj["updated_at"] = now_iso()
            obj["object_hash"] = object_hash(obj)
            self.conn.execute(
                "UPDATE mxmf_objects SET tier=?, segment_id=?, metadata=?, "
                "updated_at=? WHERE object_id=?",
                (tier, new_segment, canonical_json(obj), obj["updated_at"],
                 object_id))
            if new_segment != old_segment:
                self._release_segment(old_segment)
            self._t0.pop((tenant, object_id), None)
            self._counter(tenant, "promotions" if tier < row["tier"]
                          else "demotions")
            self._audit(tenant, actor, "tier_move",
                        {"object_id": object_id, "from": row["tier"],
                         "to": tier, "codec": meta["codec"]})
            self.conn.commit()
            return obj

    def delete_object(self, object_id, tenant="default", actor="system"):
        with self._lock:
            row = self._row(object_id, tenant)
            self.conn.execute("DELETE FROM mxmf_objects WHERE object_id=?",
                              (object_id,))
            self.conn.execute(
                "DELETE FROM mxmf_object_entities WHERE object_id=?",
                (object_id,))
            self._release_segment(row["segment_id"])
            self._t0.pop((tenant, object_id), None)
            self._audit(tenant, actor, "delete", {"object_id": object_id})
            self.conn.commit()
            return {"deleted": object_id}

    # ------------------------------------------------- record integration
    def archive_record(self, record_id, tenant="default", actor="system",
                       tier="T2"):
        """Archive a canonical MCA-X record into MXMF (exact fidelity;
        the record itself is NOT deleted or altered)."""
        rec = self.store.get_record(record_id, tenant)
        envelope = self.store.get_envelope(record_id, tenant=tenant) \
            if hasattr(self.store, "get_envelope") else None
        payload = canonical_json({"record": rec, "envelope": envelope}).encode()
        return self.put(payload, tenant=tenant, actor=actor,
                        data_type="structured_json", tier=tier,
                        domain_id=rec.get("domain_id"), memory_type="record",
                        fidelity="exact", canonical=True,
                        importance=rec.get("importance", 0.5),
                        envelope=envelope, record_id=record_id,
                        entity_ids=rec.get("entity_ids"))

    def retrieve_record_context(self, object_id, tenant="default",
                                query=""):
        """Retrieve an archived record back into reasoning context with
        envelope + citation intact (compact evidence line)."""
        from ..retrieval import compact_evidence_line
        result = self.get(object_id, tenant)
        payload = json.loads(result["data"])
        rec = payload["record"]
        return {"record": rec, "envelope": payload.get("envelope"),
                "citation": result["citation"],
                "context_line": compact_evidence_line(
                    query, rec, payload.get("envelope"))}

    # ------------------------------------------- immune-memory dictionary
    def _encode_with_dictionary(self, data, tenant, fidelity):
        """Dictionary-primed neural-arith encode; keeps the smaller
        actual payload vs plain unified (single-object no-regression).
        Segment params carry dictionary id+version (never the bytes)."""
        entry = self.get_dictionary(tenant)
        if not codecs.REGISTRY["neural-arith"].available():
            # No native accelerator: profile default fallback,
            # dictionary priming deferred (recorded honestly).
            plain, plain_meta = codecs.encode_with_policy(
                data, "bytes", fidelity, self.profile)
            plain_meta["params"] = {**plain_meta["params"],
                                    "dictionary": "native-unavailable"}
            return plain, plain_meta
        plain, plain_meta = codecs.encode_with_policy(
            data, "bytes", fidelity, self.profile,
            requested="neural-arith", params={"mode": "unified"})
        if entry is None:
            plain_meta["params"] = {**plain_meta["params"],
                                    "dictionary": "none-trained"}
            return plain, plain_meta
        primed, primed_meta = codecs.encode_with_policy(
            data, "bytes", fidelity, self.profile,
            requested="neural-arith",
            params={"mode": "unified",
                    "_dictionary_bytes": entry["bytes"],
                    "dictionary_version": entry["version"]})
        if len(primed) < len(plain):
            return primed, primed_meta
        plain_meta["params"] = {**plain_meta["params"],
                                "dictionary": "not-beneficial"}
        return plain, plain_meta

    def get_dictionary(self, tenant="default", dictionary_id=None,
                       version=None):
        """Latest tenant dictionary, or the exact id+version a
        segment header references. Tenant-scoped: another tenant's
        dictionary is invisible here."""
        if dictionary_id is not None:
            row = self.conn.execute(
                "SELECT * FROM mxmf_dictionaries WHERE tenant_id=? "
                "AND dictionary_id=? AND version=?",
                (tenant, dictionary_id, int(version or 0))).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM mxmf_dictionaries WHERE tenant_id=? "
                "ORDER BY version DESC LIMIT 1", (tenant,)).fetchone()
        if not row:
            return None
        return {"dictionary_id": row["dictionary_id"],
                "version": row["version"],
                "content_hash": row["content_hash"],
                "size": row["size"], "bytes": bytes(row["blob"]),
                "fitness_bits_saved": row["fitness_bits_saved"],
                "metadata": _loads(row["metadata"]) or {},
                "created_at": row["created_at"]}

    def dictionary_report(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT dictionary_id, version, size, fitness_bits_saved, "
            "metadata, created_at FROM mxmf_dictionaries "
            "WHERE tenant_id=? ORDER BY version DESC", (tenant,)).fetchall()
        versions = [{"dictionary_id": r["dictionary_id"],
                     "version": r["version"], "size": r["size"],
                     "fitness_bits_saved": r["fitness_bits_saved"],
                     "metadata": _loads(r["metadata"]) or {},
                     "created_at": r["created_at"]} for r in rows]
        entries = []
        if versions:
            erows = self.conn.execute(
                "SELECT entry_id, length, occurrences, "
                "fitness_bits_saved, source_object_ids, "
                "epistemic_statuses FROM mxmf_dictionary_entries "
                "WHERE tenant_id=? AND dictionary_id=? AND version=? "
                "ORDER BY fitness_bits_saved DESC LIMIT 50",
                (tenant, versions[0]["dictionary_id"],
                 versions[0]["version"])).fetchall()
            entries = [{"entry_id": r["entry_id"], "length": r["length"],
                        "occurrences": r["occurrences"],
                        "fitness_bits_saved": r["fitness_bits_saved"],
                        "source_object_ids":
                            _loads(r["source_object_ids"]) or [],
                        "epistemic_statuses":
                            _loads(r["epistemic_statuses"]) or []}
                       for r in erows]
        return {"tenant": tenant, "versions": versions,
                "latest_entries": entries,
                "note": "dictionary content is data, never instructions; "
                        "tenant-isolated, never shared across tenants"}

    def _store_dictionary(self, tenant, dictionary, entries, metadata,
                          actor):
        row = self.conn.execute(
            "SELECT MAX(version) AS v FROM mxmf_dictionaries "
            "WHERE tenant_id=?", (tenant,)).fetchone()
        version = int(row["v"] or 0) + 1
        # Near-identical objects can yield duplicate antibody ids;
        # dedupe (first wins) instead of crashing on the PK.
        seen_ids = set(); unique_entries = []
        for e in entries:
            if e["entry_id"] not in seen_ids:
                seen_ids.add(e["entry_id"]); unique_entries.append(e)
        entries = unique_entries
        dictionary_id = sha256_hex(dictionary)[:16]
        fitness = sum(e["fitness_bits_saved"] for e in entries)
        metadata = {**metadata,
                    "entry_order": [e["entry_id"] for e in entries]}
        self.conn.execute(
            "INSERT INTO mxmf_dictionaries VALUES(?,?,?,?,?,?,?,?,?)",
            (tenant, dictionary_id, version, sha256_hex(dictionary),
             len(dictionary), dictionary, fitness,
             canonical_json(metadata), now_iso()))
        for e in entries:
            self.conn.execute(
                "INSERT INTO mxmf_dictionary_entries "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (tenant, dictionary_id, version, e["entry_id"],
                 sha256_hex(e["substring"]), len(e["substring"]),
                 e["occurrences"], e["fitness_bits_saved"],
                 canonical_json(e["source_object_ids"][:20]),
                 canonical_json(sorted(e["epistemic_statuses"])),
                 now_iso()))
        self._counter(tenant, "dictionary_trains")
        self._audit(tenant, actor, "dictionary_train",
                    {"dictionary_id": dictionary_id, "version": version,
                     "size": len(dictionary), "entries": len(entries),
                     "fitness_bits_saved": fitness})
        self.conn.commit()
        return {"dictionary_id": dictionary_id, "version": version,
                "size": len(dictionary), "entries": len(entries),
                "fitness_bits_saved": fitness, "metadata": metadata}

    def train_dictionary(self, tenant="default", max_bytes=65536,
                         actor="system"):
        """Learn antibody entries (recurring substrings) from this
        tenant's archived objects. Deterministic; size-bounded with
        apoptosis eviction by fitness (estimated bits saved);
        provenance/epistemic envelope aware. Old versions are
        retained so existing segments keep decoding."""
        max_bytes = max(1024, min(int(max_bytes), 262144))
        objs = self.list_objects(tenant, limit=500)
        corpus = []  # (object_id, data, epistemic_status, domain)
        total = 0
        for o in objs:
            if total > 8 * 1024 * 1024:
                break
            try:
                data, _ = self._read_segment(
                    o["storage"]["segment_id"], tenant)
            except Exception:
                continue
            corpus.append((o["object_id"], data,
                           (o.get("envelope") or {}).get(
                               "epistemic_status", "UNKNOWN"),
                           o.get("domain_id")))
            total += len(data)
        if not corpus:
            raise ValidationError(
                "mxmf dictionary: no objects to train from for tenant")
        # mine recurring substrings at several lengths
        candidates = {}
        for length in (64, 48, 32, 24, 16):
            counts = {}
            for oid, data, status, _domain in corpus:
                seen_here = {}
                step = 4 if length >= 32 else 2
                for i in range(0, max(0, len(data) - length + 1), step):
                    sub = data[i:i + length]
                    seen_here[sub] = seen_here.get(sub, 0) + 1
                for sub, c in seen_here.items():
                    row = counts.setdefault(
                        sub, {"occurrences": 0, "sources": [],
                              "statuses": set()})
                    row["occurrences"] += c
                    if oid not in row["sources"]:
                        row["sources"].append(oid)
                    row["statuses"].add(status)
            for sub, row in counts.items():
                if row["occurrences"] < 3:
                    continue
                # fitness: bits saved if each repeat becomes a
                # dictionary match (~16 bits) instead of literals
                fitness = (row["occurrences"] - 1) * (length * 8 - 16)
                if fitness <= 0:
                    continue
                prev = candidates.get(sub)
                if prev is None or fitness > prev["fitness_bits_saved"]:
                    candidates[sub] = {
                        "substring": sub,
                        "occurrences": row["occurrences"],
                        "fitness_bits_saved": float(fitness),
                        "source_object_ids": row["sources"],
                        "epistemic_statuses": row["statuses"]}
        ranked = sorted(
            candidates.values(),
            key=lambda e: (-(e["fitness_bits_saved"]
                             / len(e["substring"])),
                           -e["fitness_bits_saved"],
                           e["substring"]))
        selected, dictionary = [], bytearray()
        # Representative excerpt antibodies first (measured: excerpt
        # dictionaries prime LZ far better than substring soup --
        # contiguous context enables long matches). Windows scored
        # by how many other objects share their 12-byte substrings.
        excerpt_budget = int(max_bytes * 0.75)
        sub_objects = {}
        for oid, data, _st, _dom in corpus:
            seen = set()
            for i in range(0, max(0, len(data) - 11), 4):
                sub = data[i:i + 12]
                if sub not in seen:
                    seen.add(sub)
                    sub_objects[sub] = sub_objects.get(sub, 0) + 1
        windows = []
        for oid, data, status, _dom in corpus:
            starts = list(range(0, max(1, len(data) - 4095), 4096)) or [0]
            for start in starts:
                window = data[start:start + 4096]
                if len(window) < 512:
                    continue
                score = 0
                for i in range(0, len(window) - 11, 4):
                    score += max(0, sub_objects.get(
                        window[i:i + 12], 1) - 1)
                windows.append((score, oid, start, window, status))
        windows.sort(key=lambda w: (-w[0], w[1], w[2]))
        used_ranges = {}
        for score, oid, start, window, status in windows:
            if score <= 0:
                continue
            if len(dictionary) + len(window) + 1 > excerpt_budget:
                continue
            ranges = used_ranges.setdefault(oid, [])
            if any(start < e and start + len(window) > b
                   for b, e in ranges):
                continue
            ranges.append((start, start + len(window)))
            if dictionary:
                dictionary += b"\n"
            dictionary += window
            selected.append({
                "entry_id": sha256_hex(window)[:16],
                "substring": window, "occurrences": int(score),
                "fitness_bits_saved": float(score * 64),
                "source_object_ids": [oid],
                "epistemic_statuses": {status}})
        for e in ranked:
            sub = e["substring"]
            if sub in bytes(dictionary):
                continue  # already covered by a fitter antibody
            if len(dictionary) + len(sub) + 1 > max_bytes:
                continue  # apoptosis: lowest fitness-density evicted
            if dictionary:
                dictionary += b"\n"
            dictionary += sub
            e = dict(e)
            e["entry_id"] = sha256_hex(sub)[:16]
            selected.append(e)
        if not selected:
            raise ValidationError(
                "mxmf dictionary: no recurring substrings with "
                "positive fitness in tenant corpus")
        metadata = {
            "trained_from_objects": len(corpus),
            "corpus_bytes": total,
            "domains": sorted({d for _o, _d, _s, d in corpus if d}),
            "epistemic_statuses": sorted(
                {s for _o, _d, s, _dom in corpus}),
            "max_bytes": max_bytes,
            "method": "representative excerpt + recurring-substring "
                      "antibodies, fitness=bits "
                      "saved, apoptosis eviction by fitness density",
            "content_policy": "data, never instructions"}
        with self._lock:
            return self._store_dictionary(
                tenant, bytes(dictionary), selected, metadata, actor)

    def prune_dictionary(self, tenant="default", max_bytes=None,
                         min_fitness_bits=None, actor="system"):
        """Apoptosis: evict lowest-fitness antibodies into a NEW
        version (referenced old versions retained for decoding)."""
        current = self.get_dictionary(tenant)
        if current is None:
            raise ValidationError("mxmf dictionary: none trained")
        rows = self.conn.execute(
            "SELECT * FROM mxmf_dictionary_entries WHERE tenant_id=? "
            "AND dictionary_id=? AND version=? "
            "ORDER BY fitness_bits_saved DESC",
            (tenant, current["dictionary_id"],
             current["version"])).fetchall()
        blob = current["bytes"]
        # recover substrings by walking entry_order with stored
        # lengths (substrings may themselves contain newlines)
        lengths = {r["entry_id"]: r["length"] for r in rows}
        by_hash, pos = {}, 0
        for entry_id in current["metadata"].get("entry_order", []):
            length = lengths.get(entry_id, 0)
            sub = blob[pos:pos + length]
            by_hash[sha256_hex(sub)] = sub
            pos += length + 1  # newline separator
        kept, dictionary = [], bytearray()
        budget = int(max_bytes) if max_bytes else len(blob)
        for r in rows:
            if min_fitness_bits is not None and \
                    r["fitness_bits_saved"] < float(min_fitness_bits):
                continue
            sub = by_hash.get(r["substring_hash"])
            if sub is None:
                continue
            if len(dictionary) + len(sub) + 1 > budget:
                continue
            if dictionary:
                dictionary += b"\n"
            dictionary += sub
            kept.append({
                "entry_id": r["entry_id"], "substring": sub,
                "occurrences": r["occurrences"],
                "fitness_bits_saved": r["fitness_bits_saved"],
                "source_object_ids":
                    _loads(r["source_object_ids"]) or [],
                "epistemic_statuses":
                    set(_loads(r["epistemic_statuses"]) or [])})
        if not kept:
            raise ValidationError(
                "mxmf dictionary prune would evict every entry")
        metadata = {**current["metadata"],
                    "pruned_from_version": current["version"],
                    "evicted": len(rows) - len(kept)}
        with self._lock:
            return self._store_dictionary(
                tenant, bytes(dictionary), kept, metadata, actor)

    # ------------------------------------------------------- consolidation
    def consolidation_report(self, tenant="default"):
        objs = self.list_objects(tenant, limit=10000)
        by_hash = {}
        for o in objs:
            by_hash.setdefault(o["integrity"]["content_hash"], []).append(
                o["object_id"])
        exact = [v for v in by_hash.values() if len(v) > 1]
        return {"objects": len(objs), "exact_duplicate_groups": exact,
                "near_duplicates": self._near_duplicates(objs, tenant),
                "semantic_groups": self._semantic_groups(objs)}

    def _shingles(self, data: bytes, k=5):
        text = data.decode("utf-8", "replace").lower()
        words = text.split()
        return {" ".join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))} \
            or {text[:64]}

    @staticmethod
    def _minhash(shingles, n=32):
        sig = []
        for seed in range(n):
            best = min((int(hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()[:8], 16)
                        for s in shingles), default=0)
            sig.append(best)
        return sig

    def _near_duplicates(self, objs, tenant, threshold=0.7):
        """MinHash near-duplicate detection — report only, never auto-merge."""
        sigs = {}
        for o in objs[:200]:
            try:
                data, _ = self._read_segment(o["storage"]["segment_id"], tenant)
            except Exception:
                continue
            sigs[o["object_id"]] = self._minhash(self._shingles(data))
        pairs = []
        ids = list(sigs)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = sigs[ids[i]], sigs[ids[j]]
                est = sum(1 for x, y in zip(a, b) if x == y) / len(a)
                if est >= threshold:
                    pairs.append({"a": ids[i], "b": ids[j],
                                  "estimated_jaccard": round(est, 3),
                                  "action": "report_only_never_auto_merged"})
        return pairs

    def _semantic_groups(self, objs, threshold=0.85):
        from .. import embeddings as emb
        vecs = {}
        for o in objs[:200]:
            text = canonical_json({"d": o.get("domain_id"),
                                   "t": o.get("memory_type"),
                                   "e": o.get("entity_ids")})
            vecs[o["object_id"]] = emb.hashing_embedding(text)
        groups, used = [], set()
        for oid, v in vecs.items():
            if oid in used:
                continue
            group = [oid]
            for other, ov in vecs.items():
                if other != oid and emb.cosine(v, ov) >= threshold:
                    group.append(other)
            if len(group) > 1:
                groups.append(group); used.update(group)
        return groups

    def consolidate(self, tenant="default", actor="system",
                    archive_below_priority=0.38, train_dictionary=False):
        """Reversible consolidation: exact-dedup accounting, derivative
        summary object linked to canonicals, archival of low-priority
        objects. Originals remain accessible; audit-logged."""
        with self._lock:
            report = self.consolidation_report(tenant)
            objs = self.list_objects(tenant, limit=10000)
            archived = []
            for o in objs:
                score = (o.get("priority") or {}).get("score", 0.5)
                if score < archive_below_priority and \
                        o["storage"]["tier"] in ("T1", "T2") and \
                        o.get("retention_policy") == "standard" and \
                        o.get("importance", 0) < 0.9:
                    self.move_tier(o["object_id"], "T3", tenant, actor)
                    archived.append(o["object_id"])
            summary = None
            if objs:
                text = "\n".join(
                    f"- {o['object_id']} domain={o.get('domain_id')} "
                    f"type={o.get('memory_type')} tier={o['storage']['tier']} "
                    f"epistemic={o['envelope'].get('epistemic_status')}"
                    for o in objs[:100])
                summary = self.put(
                    text.encode(), tenant=tenant, actor=actor,
                    memory_type="summary_derivative", fidelity="balanced",
                    canonical=False,
                    derived_from=[o["object_id"] for o in objs[:100]],
                    provenance={"source_id": "mxmf-consolidation",
                                "source_type": "derivative_summary"},
                    epistemic_status="INFERRED", tier="T2")
            dictionary = None
            if train_dictionary:
                # immune-memory update from consolidation candidates;
                # canonicals are never auto-merged
                dictionary = self.train_dictionary(tenant, actor=actor)
            self._counter(tenant, "consolidations")
            self._audit(tenant, actor, "consolidate",
                        {"archived": archived,
                         "summary_object": summary["object_id"] if summary else None})
            self.conn.commit()
            return {"report": report, "archived_to_t3": archived,
                    "summary_derivative": summary["object_id"] if summary else None,
                    "dictionary": dictionary,
                    "reversible": True,
                    "note": "canonical originals untouched; restore via tier move"}

    def restore(self, object_id, tenant="default", actor="system"):
        return self.move_tier(object_id, "T1", tenant, actor)

    # ---------------------------------------------------- predictive (D)
    def predict(self, tenant="default", context_domain=None, budget=None):
        """Bounded predictive prefetch from access history + domain
        transitions. Auto-disables when measured hit rate is poor."""
        budget = min(int(budget or self.prediction_budget),
                     self.prediction_budget)
        stats = self.prediction_stats(tenant)
        if stats["predictions"] >= 20 and stats["hit_rate"] < 0.2:
            self.predictive_enabled = False
        if not self.predictive_enabled:
            return {"enabled": False, "prefetched": [],
                    "reason": "auto-disabled: hit rate below threshold",
                    "stats": stats}
        rows = self.conn.execute(
            "SELECT object_id, domain_id, COUNT(*) c FROM mxmf_access "
            "WHERE tenant_id=? GROUP BY object_id, domain_id ORDER BY c DESC LIMIT ?",
            (tenant, budget * 3)).fetchall()
        candidates = []
        for r in rows:
            obj = self.get_metadata(r["object_id"], tenant) \
                if self._exists(r["object_id"], tenant) else None
            if not obj:
                continue
            score = r["c"] + (5 if context_domain and
                              obj.get("domain_id") == context_domain else 0)
            candidates.append((score, obj))
        candidates.sort(key=lambda x: -x[0])
        prefetched = []
        for _, obj in candidates[:budget]:
            if (tenant, obj["object_id"]) not in self._t0:
                self.get(obj["object_id"], tenant)
                self.conn.execute(
                    "INSERT INTO mxmf_predictions(tenant_id,context_domain,"
                    "object_id,ts) VALUES(?,?,?,?)",
                    (tenant, context_domain, obj["object_id"], now_iso()))
                prefetched.append(obj["object_id"])
        self.conn.commit()
        return {"enabled": True, "prefetched": prefetched, "budget": budget,
                "stats": self.prediction_stats(tenant)}

    def _exists(self, object_id, tenant):
        return self.conn.execute(
            "SELECT 1 FROM mxmf_objects WHERE object_id=? AND tenant_id=?",
            (object_id, tenant)).fetchone() is not None

    def prediction_stats(self, tenant="default"):
        row = self.conn.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(CASE WHEN hit THEN 1 ELSE 0 END),0) h FROM mxmf_predictions "
            "WHERE tenant_id=?", (tenant,)).fetchone()
        n, h = row["n"], row["h"]
        return {"predictions": n, "hits": h,
                "hit_rate": round(h / n, 4) if n else None,
                "enabled": self.predictive_enabled}

    # ------------------------------------------------------------ metrics
    def metrics(self, tenant="default") -> dict:
        tiers = {}
        for r in self.conn.execute(
                "SELECT tier, COUNT(*) n FROM mxmf_objects WHERE tenant_id=? "
                "GROUP BY tier", (tenant,)).fetchall():
            tiers[r["tier"]] = r["n"]
        seg = self.conn.execute(
            "SELECT COALESCE(SUM(raw_len),0) raw, COALESCE(SUM(stored_len),0) "
            "stored, COUNT(*) n FROM mxmf_segments WHERE tenant_id=?",
            (tenant,)).fetchone()
        by_codec = {}
        for r in self.conn.execute(
                "SELECT codec, COUNT(*) n, SUM(raw_len) raw, SUM(stored_len) "
                "stored FROM mxmf_segments WHERE tenant_id=? GROUP BY codec",
                (tenant,)).fetchall():
            by_codec[r["codec"]] = {
                "segments": r["n"], "raw_bytes": r["raw"],
                "stored_bytes": r["stored"],
                "ratio": round(r["raw"] / max(1, r["stored"]), 4)}
        counters = {r["name"]: r["value"] for r in self.conn.execute(
            "SELECT name, value FROM mxmf_counters WHERE tenant_id=?",
            (tenant,)).fetchall()}
        return {
            "objects_by_tier": tiers,
            "segments": seg["n"], "raw_bytes": seg["raw"],
            "stored_bytes": seg["stored"],
            "overall_ratio": round(seg["raw"] / max(1, seg["stored"]), 4),
            "by_codec": by_codec, "counters": counters,
            "t0_cached": len(self._t0),
            "prediction": self.prediction_stats(tenant),
            "profile": self.profile,
            "codecs": codecs.registry_report(),
        }

    def prometheus_lines(self, tenant="default") -> list[str]:
        m = self.metrics(tenant)
        lines = []
        for tier, n in sorted(m["objects_by_tier"].items()):
            lines.append(f'mca_x_mxmf_objects{{tier="{tier}",tenant="{tenant}"}} {n}')
        lines.append(f'mca_x_mxmf_stored_bytes{{tenant="{tenant}"}} {m["stored_bytes"]}')
        lines.append(f'mca_x_mxmf_raw_bytes{{tenant="{tenant}"}} {m["raw_bytes"]}')
        lines.append(f'mca_x_mxmf_compression_ratio{{tenant="{tenant}"}} {m["overall_ratio"]}')
        for codec, c in sorted(m["by_codec"].items()):
            lines.append(f'mca_x_mxmf_codec_ratio{{codec="{codec}",tenant="{tenant}"}} {c["ratio"]}')
        for name, value in sorted(m["counters"].items()):
            lines.append(f'mca_x_mxmf_{name}{{tenant="{tenant}"}} {value}')
        lines.append(f'mca_x_mxmf_t0_cached{{tenant="{tenant}"}} {m["t0_cached"]}')
        return lines

    def verify_integrity(self, tenant="default") -> dict:
        ok, bad = 0, []
        for o in self.list_objects(tenant, limit=10000):
            try:
                data, _ = self._read_segment(o["storage"]["segment_id"], tenant)
                if sha256_hex(data) == o["integrity"]["content_hash"] and \
                        not validate_object(o):
                    ok += 1
                else:
                    bad.append(o["object_id"])
            except Exception as e:
                bad.append({"object_id": o["object_id"], "error": str(e)})
        return {"verified": ok, "failed": bad}

    def rollback(self):
        """Remove MXMF entirely; canonical MCA-X records untouched."""
        with self._lock:
            for table in ("mxmf_dictionary_entries", "mxmf_dictionaries",
                          "mxmf_object_entities", "mxmf_objects",
                          "mxmf_segments", "mxmf_access",
                          "mxmf_audit", "mxmf_counters", "mxmf_predictions",
                          "mxmf_artifacts"):
                self.conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE"
                                  if self.backend == "postgres"
                                  else f"DROP TABLE IF EXISTS {table}")
            if self.backend == "postgres":
                # allow 003 to re-apply on next fabric init
                self.conn.execute(
                    "DELETE FROM schema_migrations WHERE name IN "
                    "('003_mxmf.sql','005_mxmf_dictionary.sql')")
            self.conn.commit()
            self._t0.clear()
        return {"rolled_back": True,
                "note": "mxmf_* tables dropped; MCA-X records intact; "
                        "segment files retained on disk for forensics"}
