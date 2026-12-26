"""Authoritative persistent store: SQLite (stdlib) relational tables.

Relational hyperedge tables are the authoritative hypergraph implementation;
a dedicated graph engine is only justified if benchmarks demand it.
PostgreSQL + pgvector schema ships in database/postgres/ as the scale-out
profile with the same logical model.
"""
from __future__ import annotations
import json, math, os, sqlite3, threading, time
from . import domains as domain_mod
from . import embeddings as emb
from . import envelope as env_mod
from . import tensors as tensor_mod
from .util import (EPISTEMIC_STATUSES, NotFoundError, ValidationError, canonical_json,
                   content_tokens, new_id, now_iso, sha256_hex)

SCHEMA = """
CREATE TABLE IF NOT EXISTS domains(
  domain_id TEXT, version TEXT, tenant_id TEXT, definition TEXT, created_at TEXT,
  PRIMARY KEY(domain_id, version, tenant_id));
CREATE TABLE IF NOT EXISTS records(
  record_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT, record_type TEXT,
  content TEXT, entity_ids TEXT, dimensions TEXT, attributes TEXT,
  epistemic_status TEXT, confidence REAL, provenance TEXT, relationships TEXT,
  schema_version TEXT, acl TEXT, layer INTEGER, importance REAL,
  valid_from TEXT, valid_until TEXT, archived INTEGER DEFAULT 0,
  version INTEGER DEFAULT 1, created_at TEXT, updated_at TEXT, embedding TEXT,
  superseded_by TEXT);
CREATE INDEX IF NOT EXISTS idx_records_domain ON records(tenant_id, domain_id, archived);
CREATE INDEX IF NOT EXISTS idx_records_epistemic ON records(tenant_id, epistemic_status, archived);
CREATE INDEX IF NOT EXISTS idx_records_temporal ON records(tenant_id, valid_from, valid_until);
CREATE TABLE IF NOT EXISTS embeddings(
  record_id TEXT, tenant_id TEXT, space_id TEXT, geometry TEXT, model TEXT,
  space_version TEXT, dim INTEGER, vector TEXT, metadata TEXT, metadata_hash TEXT,
  domain_id TEXT, epistemic_status TEXT, valid_from TEXT, valid_until TEXT,
  source_id TEXT, archived INTEGER DEFAULT 0, content_hash TEXT,
  record_version INTEGER, stale INTEGER DEFAULT 0,
  created_at TEXT, updated_at TEXT,
  PRIMARY KEY(record_id, space_id));
CREATE INDEX IF NOT EXISTS idx_emb_filter ON embeddings(
  tenant_id, space_id, domain_id, epistemic_status, archived, stale);
CREATE INDEX IF NOT EXISTS idx_emb_temporal ON embeddings(tenant_id, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_emb_source ON embeddings(tenant_id, source_id);
CREATE TABLE IF NOT EXISTS record_versions(
  record_id TEXT, version INTEGER, snapshot TEXT, changed_at TEXT, PRIMARY KEY(record_id, version));
CREATE TABLE IF NOT EXISTS entities(
  entity_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT, name TEXT, entity_type TEXT,
  attributes TEXT, created_at TEXT, updated_at TEXT, version INTEGER DEFAULT 1,
  epistemic_status TEXT DEFAULT 'UNKNOWN', provenance TEXT DEFAULT '{}',
  valid_from TEXT, valid_until TEXT);
CREATE TABLE IF NOT EXISTS hyperedges(
  hyperedge_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT, relation_type TEXT,
  directed INTEGER, causal INTEGER, epistemic_status TEXT, evidence TEXT, provenance TEXT,
  valid_from TEXT, valid_until TEXT, version INTEGER DEFAULT 1, created_at TEXT);
CREATE TABLE IF NOT EXISTS hyperedge_members(
  hyperedge_id TEXT, entity_id TEXT, role TEXT, position INTEGER,
  PRIMARY KEY(hyperedge_id, entity_id, role));
CREATE INDEX IF NOT EXISTS idx_members_entity ON hyperedge_members(entity_id);
CREATE TABLE IF NOT EXISTS tensors(
  tensor_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT, name TEXT, shape TEXT,
  representation TEXT, data TEXT, coordinates TEXT, compression TEXT, provenance TEXT,
  integrity TEXT, version INTEGER DEFAULT 1, created_at TEXT, metadata TEXT);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, tenant_id TEXT, actor TEXT,
  action TEXT, detail TEXT, trace_id TEXT);
CREATE TABLE IF NOT EXISTS routing_examples(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, query TEXT, domain_id TEXT, consent INTEGER DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS hdc_bindings(
  binding_id TEXT PRIMARY KEY, tenant_id TEXT, record_id TEXT,
  dim INTEGER, seed INTEGER, role_filler TEXT, vector TEXT,
  metadata TEXT, metadata_hash TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_hdc_tenant ON hdc_bindings(tenant_id, record_id);
CREATE TABLE IF NOT EXISTS retrieval_traces(
  trace_id TEXT PRIMARY KEY, tenant_id TEXT, query TEXT, trace TEXT, created_at TEXT);
"""

class Store:
    backend_name = "sqlite"
    def __getattribute__(self, name):
        # Thread safety: one shared DB connection; serialize every method
        # call (RLock, so nested calls from the same thread are fine).
        # Found by the v0.3.0 load smoke (sqlite3.InterfaceError under
        # parallel clients). SQLite profile is single-node by design;
        # Postgres profile serializes per process — scale with replicas.
        attr = object.__getattribute__(self, name)
        if name.startswith("__") or not callable(attr) or \
                not hasattr(type(self), name):
            return attr
        try:
            lock = object.__getattribute__(self, "_lock")
        except AttributeError:
            return attr
        def locked(*args, **kwargs):
            with lock:
                return attr(*args, **kwargs)
        return locked

    def __init__(self, path: str = ":memory:"):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=30000")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.RLock()
        self._cache = {}  # read caches, invalidated on every write
        self._verified_envelopes = set()  # sha256(metadata json) already verified
        with self._lock:
            self.conn.executescript(SCHEMA)
            self._migrate()
            self.conn.commit()

    # ---------------- schema migration / backfill (v0.3.0) ----------------
    def _add_column(self, table, column, decl):
        cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def _migrate(self):
        """Upgrade v0.1/v0.2 databases in place, idempotently: add new
        columns and backfill a metadata-carrying vector row per record per
        space from the legacy bare {space, vector} blob + record metadata.
        Re-running is a no-op for rows that already exist."""
        self._add_column("records", "superseded_by", "TEXT")
        self._add_column("entities", "epistemic_status", "TEXT DEFAULT 'UNKNOWN'")
        self._add_column("entities", "provenance", "TEXT DEFAULT '{}'")
        self._add_column("entities", "valid_from", "TEXT")
        self._add_column("entities", "valid_until", "TEXT")
        self._add_column("tensors", "metadata", "TEXT")
        self._add_column("routing_examples", "consent", "INTEGER DEFAULT 0")
        self.backfill_embeddings()

    def backfill_embeddings(self) -> dict:
        """Create envelope-carrying rows for records that lack them.
        Idempotent; legacy Euclidean vectors are preserved exactly, the
        Poincaré row is derived from content."""
        created = 0
        rows = self.conn.execute("SELECT * FROM records").fetchall()
        for row in rows:
            rec = self._row_to_record(row)
            have = {r["space_id"] for r in self.conn.execute(
                "SELECT space_id FROM embeddings WHERE record_id=?", (rec["record_id"],))}
            legacy = None
            if row["embedding"]:
                try: legacy = json.loads(row["embedding"])
                except Exception: legacy = None
            for space_id in ("euclidean-hash-v1", "poincare-hash-v1"):
                if space_id in have: continue
                if space_id == "euclidean-hash-v1" and legacy and legacy.get("vector"):
                    vector = legacy["vector"]
                    space = legacy.get("space") or emb.SPACES[space_id]
                else:
                    e = emb.embed(rec["content"], space_id)
                    vector, space = e["vector"], e["space"]
                env = env_mod.build_envelope(
                    rec, space,
                    derivation_event={"event": "envelope_backfill",
                                      "from": "legacy_bare_vector" if legacy else "record",
                                      "at": now_iso()})
                self._upsert_embedding_row(rec, space, vector, env)
                created += 1
        return {"backfilled_embedding_rows": created, "records_seen": len(rows)}

    def _upsert_embedding_row(self, rec, space, vector, env):
        prov = env.get("provenance") or {}
        temporal = env.get("temporal") or {}
        ts = now_iso()
        self.conn.execute("""INSERT OR REPLACE INTO embeddings VALUES
          (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (rec["record_id"], rec.get("tenant_id", "default"), space["space_id"],
           space.get("geometry"), space.get("model"), str(space.get("version", "1")),
           space.get("dim", len(vector)), canonical_json(vector),
           canonical_json(env), env["metadata_hash"], env.get("domain_id"),
           env.get("epistemic_status"), temporal.get("valid_from"),
           temporal.get("valid_until"), prov.get("source_id"),
           1 if env.get("archived") else 0, env.get("content_hash"),
           env.get("record_version"), 0, env.get("created_at") or ts, ts))

    def _sync_embeddings(self, rec, supplied=None):
        """Atomically (caller's transaction) write envelope-carrying vectors
        for both built-in spaces plus any supplied adapter spaces. A
        supplied envelope that verifies and matches the content is stored
        verbatim (export/edge-sync round-trip); otherwise rebuilt."""
        supplied_by_space = {}
        for item in supplied or []:
            if isinstance(item, dict) and item.get("space"):
                supplied_by_space[item["space"].get("space_id")] = item
        for space_id in ("euclidean-hash-v1", "poincare-hash-v1"):
            item = supplied_by_space.pop(space_id, None)
            if item and self._supplied_envelope_ok(item, rec):
                self._upsert_embedding_row(rec, item["space"], item["vector"],
                                           item["metadata_envelope"])
            else:
                e = emb.embed(rec["content"], space_id)
                env = env_mod.build_envelope(rec, e["space"])
                self._upsert_embedding_row(rec, e["space"], e["vector"], env)
        supplied_trained = False
        for space_id, item in supplied_by_space.items():  # trained-model spaces
            if item.get("vector") and self._supplied_envelope_ok(item, rec):
                self._upsert_embedding_row(rec, item["space"], item["vector"],
                                           item["metadata_envelope"])
                supplied_trained = True
        if not supplied_trained:
            # Real embedding provider (hosted/Ollama/llama.cpp/vLLM/local ST):
            # store its vector in its own space with the identical envelope.
            # Failure keeps hashing rows; /ready surfaces provider status.
            try:
                adapter = emb.embedding_adapter_from_env()
                if adapter is not None:
                    item = adapter.embed_one(rec["content"], rec)
                    self._upsert_embedding_row(rec, item["space"], item["vector"],
                                               item["metadata_envelope"])
            except Exception:
                pass

    @staticmethod
    def _supplied_envelope_ok(item, rec) -> bool:
        env = item.get("metadata_envelope") or {}
        return (not env_mod.verify_envelope(env)
                and env.get("record_id") == rec.get("record_id")
                and env.get("content_hash") == env_mod.content_hash(rec.get("content", "")))

    def close(self): self.conn.close()
    def ping(self) -> bool:
        try:
            self.conn.execute("SELECT 1").fetchone(); return True
        except Exception:
            return False
    def _invalidate(self): self._cache.clear()
    def _envelope_intact(self, metadata_json: str) -> bool:
        digest = sha256_hex(metadata_json)
        if digest in self._verified_envelopes: return True
        try:
            ok = not env_mod.verify_envelope(json.loads(metadata_json))
        except Exception:
            ok = False
        if ok: self._verified_envelopes.add(digest)
        return ok
    def _audit(self, tenant, actor, action, detail, trace_id=""):
        self._invalidate()
        self.conn.execute("INSERT INTO audit_log(ts,tenant_id,actor,action,detail,trace_id) VALUES(?,?,?,?,?,?)",
                          (now_iso(), tenant, actor, action, canonical_json(detail)[:2000], trace_id))
    def audit_log(self, tenant="default", limit=100):
        rows = self.conn.execute("SELECT * FROM audit_log WHERE tenant_id=? ORDER BY id DESC LIMIT ?",
                                 (tenant, limit)).fetchall()
        return [dict(r) for r in rows]

    # ---------------- domains ----------------
    def seed_domains(self, tenant="default"):
        for d in domain_mod.SEED_DOMAINS:
            self.upsert_domain(d, tenant=tenant, _seed=True)
        return len(domain_mod.SEED_DOMAINS)

    def upsert_domain(self, definition: dict, tenant="default", actor="system", _seed=False):
        errors = domain_mod.validate_domain_definition(definition)
        if errors: raise ValidationError("; ".join(errors))
        d = dict(definition)
        d.setdefault("schema_version", "1.0")
        for f, default in [("ontology",{}),("type_definitions",{}),("valid_values",{}),
                           ("permitted_operations",["create_record","search","validate"]),
                           ("required_evidence",[]),("validation_rules",[]),("contradiction_rules",[]),
                           ("temporal_semantics","as-of"),("cross_domain_compatibility",[]),("keywords",[])]:
            d.setdefault(f, default)
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO domains VALUES(?,?,?,?,?)",
                (d["domain_id"], str(d["schema_version"]), tenant, canonical_json(d), now_iso()))
            self._invalidate()
            if not _seed: self._audit(tenant, actor, "domain.upsert", {"domain_id": d["domain_id"]})
            self.conn.commit()
        return d

    def get_domain(self, domain_id, tenant="default"):
        row = self.conn.execute(
            "SELECT definition FROM domains WHERE domain_id=? AND tenant_id=? ORDER BY version DESC LIMIT 1",
            (domain_id, tenant)).fetchone()
        if not row and tenant != "default":  # shared seeded registry fallback
            return self.get_domain(domain_id, "default")
        if not row: raise NotFoundError(f"domain '{domain_id}' not found")
        return json.loads(row["definition"])

    def list_domains(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT definition FROM domains WHERE tenant_id=? ORDER BY domain_id, version", (tenant,)).fetchall()
        if not rows and tenant != "default":
            return self.list_domains("default")
        latest = {}
        for r in rows:
            d = json.loads(r["definition"]); latest[d["domain_id"]] = d
        return [latest[k] for k in sorted(latest)]

    def validate_against_domain(self, domain_id, record, tenant="default"):
        domain = self.get_domain(domain_id, tenant)
        errors = domain_mod.validate_record(domain, record)
        return {"domain_id": domain_id, "valid": not errors, "errors": errors,
                "schema_version": domain.get("schema_version")}

    # ---------------- memory records ----------------
    def create_record(self, record: dict, tenant="default", actor="system"):
        domain_id = record.get("domain_id")
        if not domain_id: raise ValidationError("domain_id: required")
        domain = self.get_domain(domain_id, tenant)
        rec = dict(record)
        supplied_embeddings = rec.pop("embeddings", None) or rec.pop("metadata_embeddings", None)
        single_env = rec.pop("metadata_envelope", None)
        if single_env and not supplied_embeddings:
            supplied_embeddings = [{"space": single_env.get("embedding_space"),
                                    "vector": rec.pop("embedding_vector", None),
                                    "metadata_envelope": single_env}]
        rec.pop("embedding_vector", None)
        rec.setdefault("record_type", "note")
        rec.setdefault("epistemic_status", "UNKNOWN")
        rec.setdefault("confidence", None)  # uncalibrated until measured
        rec.setdefault("entity_ids", []); rec.setdefault("attributes", {})
        rec.setdefault("provenance", {}); rec.setdefault("relationships", [])
        rec.setdefault("schema_version", domain.get("schema_version", "1.0"))
        rec.setdefault("acl", {"tenant_id": tenant, "visibility": "tenant"})
        rec.setdefault("layer", 3); rec.setdefault("importance", 0.5)
        rec.setdefault("dimensions", {})
        dims = rec["dimensions"]
        dims.setdefault("semantic", {"domain_id": domain_id})
        dims.setdefault("temporal", {"valid_from": rec.get("valid_from"), "valid_until": rec.get("valid_until")})
        dims.setdefault("relational", {"entity_ids": rec["entity_ids"], "relationships": rec["relationships"]})
        dims.setdefault("causal", (rec["attributes"] or {}).get("causal", {}))
        dims.setdefault("epistemic", {"status": rec["epistemic_status"], "confidence": rec["confidence"]})
        dims.setdefault("abstraction", (rec["attributes"] or {}).get("abstraction", "instance"))
        errors = domain_mod.validate_record(domain, rec)
        if errors: raise ValidationError("; ".join(errors))  # rejected pre-commit
        record_id = rec.get("record_id") or new_id()
        embedding = emb.embed(rec["content"], "euclidean-hash-v1")
        ts = now_iso()
        with self._lock:
            exists = self.conn.execute(
                "SELECT version, created_at, provenance FROM records WHERE record_id=?",
                (record_id,)).fetchone()
            version = (exists["version"] + 1) if exists else 1
            if exists and not supplied_embeddings:
                # provenance derivation is append-only across updates
                prov = dict(rec.get("provenance") or {})
                prior = []
                try: prior = (json.loads(exists["provenance"] or "{}").get("derivation") or [])
                except Exception: pass
                prov["derivation"] = list(prov.get("derivation") or prior) + [
                    {"event": "record_update", "previous_version": exists["version"],
                     "actor": actor, "at": ts}]
                rec["provenance"] = prov
            rec.update({"record_id": record_id, "tenant_id": tenant, "version": version,
                        "created_at": rec.get("created_at") or (exists["created_at"] if exists else ts),
                        "updated_at": ts,
                        "embedding_ref": {"space_id": "euclidean-hash-v1",
                                          "spaces": ["euclidean-hash-v1", "poincare-hash-v1"]}})
            self.conn.execute("""INSERT OR REPLACE INTO records VALUES
              (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
              (record_id, tenant, domain_id, rec["record_type"], rec["content"],
               canonical_json(rec["entity_ids"]), canonical_json(dims), canonical_json(rec["attributes"]),
               rec["epistemic_status"], rec["confidence"], canonical_json(rec["provenance"]),
               canonical_json(rec["relationships"]), str(rec["schema_version"]), canonical_json(rec["acl"]),
               rec["layer"], float(rec["importance"]), rec.get("valid_from"), rec.get("valid_until"),
               1 if rec.get("archived") else 0, version, rec["created_at"], ts,
               canonical_json(embedding), rec.get("superseded_by")))
            self.conn.execute("INSERT OR REPLACE INTO record_versions VALUES(?,?,?,?)",
                              (record_id, version, canonical_json(rec), ts))
            # envelope-carrying vectors, same transaction as the record write
            self._sync_embeddings(rec, supplied_embeddings)
            self._audit(tenant, actor, "memory.create", {"record_id": record_id, "domain_id": domain_id})
            self.conn.commit()
        return self.get_record(record_id, tenant)

    def _row_to_record(self, row):
        r = dict(row)
        for f in ("entity_ids","dimensions","attributes","provenance","relationships","acl"):
            r[f] = json.loads(r[f] or ("[]" if f in ("entity_ids","relationships") else "{}"))
        r["embedding_ref"] = {"space_id": "euclidean-hash-v1",
                              "spaces": ["euclidean-hash-v1", "poincare-hash-v1"]}
        r.pop("embedding", None)
        r["archived"] = bool(r["archived"])
        return r

    def get_record(self, record_id, tenant="default"):
        row = self.conn.execute("SELECT * FROM records WHERE record_id=? AND tenant_id=?",
                                (record_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"record '{record_id}' not found")
        rec = self._row_to_record(row)
        env = self.get_envelope(record_id, tenant=tenant)
        if env: rec["metadata_envelope"] = env
        return rec

    # ---------------- lifecycle sync (v0.3.0) ----------------
    def update_record(self, record_id, changes: dict, tenant="default", actor="system"):
        rec = self.get_record(record_id, tenant)
        rec.pop("metadata_envelope", None)
        rec.update(changes); rec["record_id"] = record_id
        return self.create_record(rec, tenant=tenant, actor=actor)

    def set_epistemic_status(self, record_id, status, tenant="default", actor="system"):
        if status not in EPISTEMIC_STATUSES: raise ValidationError("epistemic_status: invalid")
        return self.update_record(record_id, {"epistemic_status": status}, tenant, actor)

    def mark_contradicted(self, record_id, tenant="default", actor="system"):
        return self.set_epistemic_status(record_id, "CONTRADICTED", tenant, actor)

    def mark_contradictions(self, tenant="default", actor="system"):
        """Explicitly mark detected contradictions CONTRADICTED (envelopes
        sync in the same transaction via update_record). Detection alone
        (detect_contradictions / search) never mutates epistemic state."""
        marked = []
        for c in self.detect_contradictions(tenant):
            try:
                rec = self.get_record(c["record_id"], tenant)
            except NotFoundError:
                continue
            if rec["epistemic_status"] != "CONTRADICTED":
                self.mark_contradicted(c["record_id"], tenant, actor)
                marked.append(c["record_id"])
        return {"marked_contradicted": marked}

    def archive_record(self, record_id, tenant="default", actor="system"):
        return self.update_record(record_id, {"archived": True, "layer": 5}, tenant, actor)

    def supersede_record(self, old_id, new_record: dict, tenant="default", actor="system"):
        """Create the replacement, then temporally close the old record:
        valid_until=now, superseded_by=<new id>, archived. Both envelopes
        update atomically with their record writes; derivation appends."""
        new = self.create_record(new_record, tenant=tenant, actor=actor)
        old = self.get_record(old_id, tenant); old.pop("metadata_envelope", None)
        prov = dict(old.get("provenance") or {})
        prov["derivation"] = list(prov.get("derivation") or []) + [
            {"event": "superseded", "superseded_by": new["record_id"], "at": now_iso()}]
        old.update({"valid_until": old.get("valid_until") or now_iso()[:10],
                    "superseded_by": new["record_id"], "archived": True,
                    "provenance": prov})
        superseded = self.create_record(old, tenant=tenant, actor=actor)
        return {"new_record": new, "superseded_record": superseded}

    def record_versions(self, record_id, tenant="default"):
        self.get_record(record_id, tenant)
        rows = self.conn.execute("SELECT version, changed_at FROM record_versions WHERE record_id=? ORDER BY version",
                                 (record_id,)).fetchall()
        return [dict(r) for r in rows]

    def list_records(self, tenant="default", domain_ids=None, include_archived=False, limit=10000):
        key = ("records", tenant, tuple(domain_ids) if domain_ids else None, include_archived, limit)
        if key in self._cache: return [dict(r) for r in self._cache[key]]
        q = "SELECT * FROM records WHERE tenant_id=?"
        args = [tenant]
        if not include_archived: q += " AND archived=0"
        if domain_ids:
            q += f" AND domain_id IN ({','.join('?'*len(domain_ids))})"; args += list(domain_ids)
        q += " ORDER BY created_at LIMIT ?"; args.append(limit)
        out = [self._row_to_record(r) for r in self.conn.execute(q, args).fetchall()]
        self._cache[key] = out
        return [dict(r) for r in out]

    def _embeddings_for(self, tenant, domain_ids=None):
        """Euclidean vectors + carried envelopes from the embeddings table
        (no join back to records for metadata)."""
        key = ("emb", tenant, tuple(domain_ids) if domain_ids else None)
        if key in self._cache: return self._cache[key]
        q = ("SELECT * FROM embeddings WHERE tenant_id=? AND space_id='euclidean-hash-v1' "
             "AND archived=0 AND stale=0")
        args = [tenant]
        if domain_ids:
            q += f" AND domain_id IN ({','.join('?'*len(domain_ids))})"; args += list(domain_ids)
        out = {}
        for r in self.conn.execute(q, args).fetchall():
            if not self._envelope_intact(r["metadata"]): continue  # tampered: never served
            env = json.loads(r["metadata"])
            out[r["record_id"]] = {"space": env["embedding_space"],
                                   "vector": json.loads(r["vector"]),
                                   "metadata_envelope": env,
                                   "metadata_hash": r["metadata_hash"]}
        self._cache[key] = out
        return out

    def embedding_rows(self, tenant="default", space_id="euclidean-hash-v1",
                       include_archived=False, include_stale=False):
        q = "SELECT * FROM embeddings WHERE tenant_id=? AND space_id=?"
        args = [tenant, space_id]
        if not include_archived: q += " AND archived=0"
        if not include_stale: q += " AND stale=0"
        out = []
        for r in self.conn.execute(q, args).fetchall():
            d = dict(r)
            d["vector"] = json.loads(d["vector"])
            d["metadata_envelope"] = json.loads(d.pop("metadata"))
            d["archived"] = bool(d["archived"]); d["stale"] = bool(d["stale"])
            d["space"] = d["metadata_envelope"].get("embedding_space") or {
                "space_id": d["space_id"], "geometry": d["geometry"],
                "model": d["model"], "version": d["space_version"], "dim": d["dim"]}
            out.append(d)
        return out

    def get_envelope(self, record_id, space_id="euclidean-hash-v1", tenant="default"):
        row = self.conn.execute(
            "SELECT metadata FROM embeddings WHERE record_id=? AND space_id=? AND tenant_id=?",
            (record_id, space_id, tenant)).fetchone()
        return json.loads(row["metadata"]) if row else None

    def verify_embeddings(self, tenant="default") -> dict:
        """Audit envelopes against records: content_hash / record_version /
        metadata_hash mismatch marks the vector stale (excluded from
        search, flagged) — never silently served."""
        stale, checked = [], 0
        with self._lock:
            rows = self.conn.execute(
                "SELECT e.record_id, e.space_id, e.metadata, e.content_hash, "
                "e.record_version, r.content, r.version FROM embeddings e "
                "LEFT JOIN records r ON r.record_id=e.record_id WHERE e.tenant_id=?",
                (tenant,)).fetchall()
            for r in rows:
                checked += 1
                env = json.loads(r["metadata"])
                bad = (bool(env_mod.verify_envelope(env)) or r["content"] is None
                       or env.get("content_hash") != env_mod.content_hash(r["content"] or "")
                       or env.get("record_version") != r["version"]
                       or r["content_hash"] != env.get("content_hash")
                       or r["record_version"] != env.get("record_version"))
                self.conn.execute(
                    "UPDATE embeddings SET stale=? WHERE record_id=? AND space_id=?",
                    (1 if bad else 0, r["record_id"], r["space_id"]))
                if bad: stale.append({"record_id": r["record_id"], "space_id": r["space_id"]})
            self._invalidate(); self.conn.commit()
        return {"checked": checked, "stale": stale}

    def repair_stale_embeddings(self, tenant="default", actor="system") -> dict:
        """Re-embed stale vectors from their records (derivation appended)."""
        report = self.verify_embeddings(tenant)
        repaired = []
        with self._lock:
            for item in report["stale"]:
                row = self.conn.execute("SELECT * FROM records WHERE record_id=? AND tenant_id=?",
                                        (item["record_id"], tenant)).fetchone()
                if not row:  # orphan vector: remove it
                    self.conn.execute("DELETE FROM embeddings WHERE record_id=? AND space_id=?",
                                      (item["record_id"], item["space_id"]))
                    continue
                rec = self._row_to_record(row)
                prov = dict(rec.get("provenance") or {})
                prov["derivation"] = list(prov.get("derivation") or []) + [
                    {"event": "stale_vector_reembedded", "space_id": item["space_id"],
                     "at": now_iso()}]
                rec["provenance"] = prov
                self.conn.execute("UPDATE records SET provenance=? WHERE record_id=?",
                                  (canonical_json(prov), rec["record_id"]))
                self._sync_embeddings(rec)
                repaired.append(item["record_id"])
            self._audit(tenant, actor, "embeddings.repair_stale", {"repaired": len(repaired)})
            self.conn.commit()
        return {"stale_found": len(report["stale"]), "repaired": sorted(set(repaired))}

    def search_embeddings(self, query=None, vector=None, tenant="default",
                          space_id="euclidean-hash-v1", top_k=8, domain_ids=None,
                          epistemic_statuses=None, as_of=None, source_id=None,
                          include_contradicted=False, include_archived=False,
                          include_hypothetical=True) -> dict:
        """Metadata-carrying vector search: filters apply on the carried
        envelope columns; every hit returns score + full envelope +
        citation. No join back to records for metadata. Stale/tampered
        rows are excluded and counted, never served."""
        if vector is None:
            if not query: raise ValidationError("query or vector: required")
            q = emb.embed(query, space_id); vector, qspace = q["vector"], q["space"]
        else:
            qspace = emb.SPACES.get(space_id) or {"space_id": space_id,
                        "geometry": "euclidean", "model": "external",
                        "version": "1", "dim": len(vector)}
        reference = str(as_of) if as_of else None
        q = "SELECT * FROM embeddings WHERE tenant_id=? AND space_id=?"
        args = [tenant, space_id]
        if not include_archived: q += " AND archived=0"
        if domain_ids:
            q += f" AND domain_id IN ({','.join('?'*len(domain_ids))})"; args += list(domain_ids)
        if epistemic_statuses:
            q += f" AND epistemic_status IN ({','.join('?'*len(epistemic_statuses))})"
            args += list(epistemic_statuses)
        elif not include_contradicted:
            q += " AND epistemic_status != 'CONTRADICTED'"
        if not include_hypothetical:
            q += " AND epistemic_status != 'HYPOTHETICAL'"
        if source_id:
            q += " AND source_id=?"; args.append(source_id)
        if reference:
            q += (" AND (valid_from IS NULL OR valid_from<=?) "
                  "AND (valid_until IS NULL OR valid_until>=?)")
            args += [reference, reference]
        # Exact bounded materialization (v0.5.0 scale): score every
        # SQL-filtered row (indexed columns), keep only (score, record_id)
        # tuples, then parse/verify envelopes ONLY for winners, refilling
        # past stale/tampered rows. Result is identical to brute force
        # (parity-tested); envelope work is O(top_k + stale), not O(n).
        geometry = (emb.SPACES.get(space_id) or {}).get("geometry")
        scored, scanned, stale_total = [], 0, 0
        for r in self.conn.execute(
                q.replace("SELECT *", "SELECT record_id, vector, stale"),
                args).fetchall():
            scanned += 1
            if r["stale"]:
                stale_total += 1
                scored.append((float("-inf"), r["record_id"], True))
                continue
            vec = json.loads(r["vector"])
            emb.check_compatible({**qspace, "dim": len(vector)},
                                 {**qspace, "dim": len(vec)})
            if geometry == "poincare":
                score = 1.0/(1.0 + emb.poincare_distance(vector, vec))
            else:
                score = emb.cosine(vector, vec)
            scored.append((score, r["record_id"], False))
        scored.sort(key=lambda t: -t[0])
        hits, stale_excluded, materialized = [], 0, 0
        for score, record_id, stale in scored:
            if len(hits) >= top_k:
                break
            if stale:
                stale_excluded += 1; continue
            r = self.conn.execute(
                "SELECT * FROM embeddings WHERE record_id=? AND tenant_id=? "
                "AND space_id=?", (record_id, tenant, space_id)).fetchone()
            if r is None:
                continue
            materialized += 1
            env = json.loads(r["metadata"])
            if not self._envelope_intact(r["metadata"]) \
                    or env.get("content_hash") != r["content_hash"] \
                    or env.get("record_version") != r["record_version"]:
                stale_excluded += 1; continue
            hits.append({"record_id": record_id, "score": round(score, 6),
                         "space_id": space_id, "metadata_envelope": env,
                         "metadata_hash": r["metadata_hash"],
                         "citation": env_mod.citation(env),
                         "epistemic_status": env["epistemic_status"],
                         "domain_id": env["domain_id"],
                         "provenance": env["provenance"],
                         "temporal": env["temporal"]})
        return {"space_id": space_id, "hits": hits,
                "stale_excluded": stale_excluded,
                "stale_in_filtered_set": stale_total,
                "candidates_scanned": scanned,
                "candidates_materialized": materialized,
                "filters": {"domain_ids": domain_ids,
                            "epistemic_statuses": epistemic_statuses,
                            "as_of": as_of, "source_id": source_id,
                            "include_contradicted": include_contradicted,
                            "include_archived": include_archived}}

    def delete_record(self, record_id, tenant="default", actor="system"):
        self.get_record(record_id, tenant)
        with self._lock:
            self.conn.execute("DELETE FROM records WHERE record_id=? AND tenant_id=?", (record_id, tenant))
            self.conn.execute("DELETE FROM record_versions WHERE record_id=?", (record_id,))
            self.conn.execute("DELETE FROM embeddings WHERE record_id=? AND tenant_id=?",
                              (record_id, tenant))
            self._audit(tenant, actor, "memory.delete", {"record_id": record_id})
            self.conn.commit()
        return {"deleted": record_id}

    def export_tenant(self, tenant="default"):
        """Logical export incl. metadata-carrying embedding rows (vector +
        envelope). import_tenant restores envelopes byte-for-byte
        (canonical JSON equality)."""
        embeddings = []
        for space_id in ("euclidean-hash-v1", "poincare-hash-v1"):
            for row in self.embedding_rows(tenant, space_id, include_archived=True,
                                           include_stale=True):
                embeddings.append({"record_id": row["record_id"], "space": row["space"],
                                   "vector": row["vector"],
                                   "metadata_envelope": row["metadata_envelope"],
                                   "metadata_hash": row["metadata_hash"]})
        # adapter spaces too
        extra = {r["space_id"] for r in self.conn.execute(
            "SELECT DISTINCT space_id FROM embeddings WHERE tenant_id=?", (tenant,))}
        for space_id in sorted(extra - {"euclidean-hash-v1", "poincare-hash-v1"}):
            for row in self.embedding_rows(tenant, space_id, include_archived=True,
                                           include_stale=True):
                embeddings.append({"record_id": row["record_id"], "space": row["space"],
                                   "vector": row["vector"],
                                   "metadata_envelope": row["metadata_envelope"],
                                   "metadata_hash": row["metadata_hash"]})
        return {"tenant_id": tenant, "exported_at": now_iso(),
                "export_schema_version": "2",
                "domains": self.list_domains(tenant),
                "records": self.list_records(tenant, include_archived=True),
                "entities": self.list_entities(tenant),
                "hyperedges": self.list_hyperedges(tenant),
                "embeddings": embeddings,
                "tensors": self.list_tensors(tenant)}

    def import_tenant(self, data: dict, tenant=None, actor="system"):
        """Restore an export_tenant payload. Records are re-created through
        the normal validated path but supplied envelopes that verify are
        stored verbatim — envelope canonical JSON round-trips exactly."""
        tenant = tenant or data.get("tenant_id", "default")
        for d in data.get("domains") or []:
            self.upsert_domain(d, tenant=tenant, actor=actor)
        for e in data.get("entities") or []:
            e = {k: v for k, v in e.items() if k not in ("metadata_envelope", "depth")}
            self.create_entity(e, tenant=tenant, actor=actor)
        by_record = {}
        for item in data.get("embeddings") or []:
            by_record.setdefault(item["record_id"], []).append(item)
        imported = 0
        for rec in data.get("records") or []:
            rec = {k: v for k, v in rec.items()
                   if k not in ("metadata_envelope", "embedding_ref", "tenant_id",
                                "version", "updated_at")}
            if by_record.get(rec.get("record_id")):
                rec["embeddings"] = by_record[rec["record_id"]]
            self.create_record(rec, tenant=tenant, actor=actor); imported += 1
        for edge in data.get("hyperedges") or []:
            edge = {k: v for k, v in edge.items() if k != "metadata_envelope"}
            self.create_hyperedge(edge, tenant=tenant, actor=actor)
        return {"tenant_id": tenant, "records_imported": imported}

    def list_tensors(self, tenant="default"):
        out = []
        for r in self.conn.execute("SELECT tensor_id FROM tensors WHERE tenant_id=?",
                                   (tenant,)).fetchall():
            out.append(self.query_tensor(r["tensor_id"], tenant=tenant))
        return out

    # contradiction / consolidation / retention
    def detect_contradictions(self, tenant="default"):
        """Same domain+subject attribute with conflicting values, or a record
        explicitly negating another via attributes.contradicts."""
        if ("contradictions", tenant) in self._cache:
            return list(self._cache[("contradictions", tenant)])
        records = self.list_records(tenant)
        contradictions = []
        by_key = {}
        for r in records:
            a = r["attributes"] or {}
            if a.get("contradicts"):
                contradictions.append({"record_id": r["record_id"], "contradicts": a["contradicts"],
                                       "reason": "explicit negation"})
            subject, predicate = a.get("subject"), a.get("predicate")
            if subject and predicate and "value" in a:
                key = (r["domain_id"], subject, predicate)
                if key in by_key and by_key[key][1] != a["value"]:
                    contradictions.append({"record_id": r["record_id"], "contradicts": by_key[key][0],
                        "reason": f"conflicting values for {subject}.{predicate}: {by_key[key][1]!r} vs {a['value']!r}"})
                else:
                    by_key[key] = (r["record_id"], a["value"])
        self._cache[("contradictions", tenant)] = contradictions
        return list(contradictions)

    def consolidate(self, tenant="default", decay_half_life_days=365.0, archive_below=0.05, actor="system"):
        """Temporal decay of importance + archival. Provenance is preserved;
        nothing is deleted by consolidation."""
        now = time.time(); archived, decayed = [], 0
        with self._lock:
            for r in self.list_records(tenant, include_archived=True):
                if r["archived"] or r["layer"] >= 5: continue
                try:
                    created = time.mktime(time.strptime(r["created_at"][:19], "%Y-%m-%dT%H:%M:%S"))
                except Exception:
                    created = now
                age_days = max(0.0, (now - created)/86400.0)
                effective = r["importance"] * (0.5 ** (age_days/decay_half_life_days))
                if effective < archive_below and r["epistemic_status"] not in ("VERIFIED",):
                    prov = dict(r.get("provenance") or {})
                    prov["derivation"] = list(prov.get("derivation") or []) + [
                        {"event": "consolidation_archive", "effective_importance": round(effective, 6),
                         "at": now_iso()}]
                    self.conn.execute(
                        "UPDATE records SET archived=1, layer=5, provenance=? WHERE record_id=?",
                        (canonical_json(prov), r["record_id"]))
                    rec = {**r, "archived": True, "layer": 5, "provenance": prov,
                           "tenant_id": tenant}
                    self._sync_embeddings(rec)  # envelope archived+derivation, same txn
                    archived.append(r["record_id"])
                elif abs(effective - r["importance"]) > 1e-9:
                    decayed += 1
            self._audit(tenant, actor, "memory.consolidate", {"archived": len(archived)})
            self.conn.commit()
        return {"archived": archived, "decayed_considered": decayed,
                "contradictions": self.detect_contradictions(tenant),
                "note": "Provenance preserved; consolidation archives, never deletes."}

    # ---------------- hypergraph ----------------
    def create_entity(self, entity: dict, tenant="default", actor="system"):
        if not entity.get("name"): raise ValidationError("name: required")
        entity_id = entity.get("entity_id") or new_id("ent_")
        ts = now_iso()
        with self._lock:
            exists = self.conn.execute("SELECT version, created_at FROM entities WHERE entity_id=? AND tenant_id=?",
                                       (entity_id, tenant)).fetchone()
            version = exists["version"]+1 if exists else 1
            created = exists["created_at"] if exists else ts
            status = entity.get("epistemic_status", "UNKNOWN")
            if status not in EPISTEMIC_STATUSES: raise ValidationError("epistemic_status: invalid")
            self.conn.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (entity_id, tenant, entity.get("domain_id"), entity["name"],
                 entity.get("entity_type","entity"), canonical_json(entity.get("attributes") or {}),
                 created, ts, version, status,
                 canonical_json(entity.get("provenance") or {}),
                 entity.get("valid_from"), entity.get("valid_until")))
            self._audit(tenant, actor, "hypergraph.entity", {"entity_id": entity_id})
            self.conn.commit()
        return self.get_entity(entity_id, tenant)

    def get_entity(self, entity_id, tenant="default"):
        row = self.conn.execute("SELECT * FROM entities WHERE entity_id=? AND tenant_id=?",
                                (entity_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"entity '{entity_id}' not found")
        return self._entity_dict(row)

    def _entity_dict(self, row):
        e = dict(row)
        e["attributes"] = json.loads(e["attributes"] or "{}")
        e["provenance"] = json.loads(e.get("provenance") or "{}")
        e["metadata_envelope"] = env_mod.build_generic_envelope(
            "entity", e["entity_id"], tenant_id=e["tenant_id"],
            domain_id=e.get("domain_id"),
            epistemic_status=e.get("epistemic_status") or "UNKNOWN",
            provenance=e["provenance"], valid_from=e.get("valid_from"),
            valid_until=e.get("valid_until"), recorded_at=e.get("created_at"),
            entity_ids=[e["entity_id"]], record_type=e.get("entity_type"),
            content=e.get("name", ""), created_at=e.get("created_at"),
            updated_at=e.get("updated_at"), record_version=e.get("version", 1),
            space={"space_id": "hypergraph-entity", "geometry": "hypergraph",
                   "model": "relational", "version": "1", "dim": None})
        return e

    def list_entities(self, tenant="default"):
        return [self._entity_dict(r) for r in self.conn.execute(
            "SELECT * FROM entities WHERE tenant_id=? ORDER BY name", (tenant,)).fetchall()]

    def create_hyperedge(self, edge: dict, tenant="default", actor="system"):
        members = edge.get("members") or []
        if len(members) < 2: raise ValidationError("hyperedge requires at least 2 members (n-ary)")
        if not edge.get("relation_type"): raise ValidationError("relation_type: required")
        status = edge.get("epistemic_status", "UNKNOWN")
        if status not in EPISTEMIC_STATUSES: raise ValidationError("epistemic_status: invalid")
        for m in members:
            self.get_entity(m["entity_id"], tenant)  # members must exist
            if not m.get("role"): raise ValidationError("each member needs a role")
        vf, vu = edge.get("valid_from"), edge.get("valid_until")
        if vf and vu and str(vf) > str(vu): raise ValidationError("valid_from must be <= valid_until")
        hid = edge.get("hyperedge_id") or new_id("he_")
        with self._lock:
            exists = self.conn.execute("SELECT version FROM hyperedges WHERE hyperedge_id=?", (hid,)).fetchone()
            version = exists["version"]+1 if exists else 1
            self.conn.execute("INSERT OR REPLACE INTO hyperedges VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (hid, tenant, edge.get("domain_id"), edge["relation_type"],
                 1 if edge.get("directed") else 0, 1 if edge.get("causal") else 0, status,
                 canonical_json(edge.get("evidence") or []), canonical_json(edge.get("provenance") or {}),
                 vf, vu, version, now_iso()))
            self.conn.execute("DELETE FROM hyperedge_members WHERE hyperedge_id=?", (hid,))
            for i, m in enumerate(members):
                self.conn.execute("INSERT INTO hyperedge_members VALUES(?,?,?,?)",
                                  (hid, m["entity_id"], m["role"], i))
            self._audit(tenant, actor, "hypergraph.hyperedge", {"hyperedge_id": hid})
            self.conn.commit()
        return self.get_hyperedge(hid, tenant)

    def get_hyperedge(self, hyperedge_id, tenant="default"):
        row = self.conn.execute("SELECT * FROM hyperedges WHERE hyperedge_id=? AND tenant_id=?",
                                (hyperedge_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"hyperedge '{hyperedge_id}' not found")
        return self._edge_dict(row)

    def _edge_dict(self, row):
        e = dict(row)
        e["directed"], e["causal"] = bool(e["directed"]), bool(e["causal"])
        e["evidence"] = json.loads(e["evidence"] or "[]")
        e["provenance"] = json.loads(e["provenance"] or "{}")
        members = self.conn.execute(
            "SELECT entity_id, role, position FROM hyperedge_members WHERE hyperedge_id=? ORDER BY position",
            (e["hyperedge_id"],)).fetchall()
        e["members"] = [dict(m) for m in members]
        e["metadata_envelope"] = env_mod.build_generic_envelope(
            "hyperedge", e["hyperedge_id"], tenant_id=e["tenant_id"],
            domain_id=e.get("domain_id"), epistemic_status=e["epistemic_status"],
            provenance=e["provenance"], valid_from=e.get("valid_from"),
            valid_until=e.get("valid_until"), recorded_at=e.get("created_at"),
            entity_ids=[m["entity_id"] for m in e["members"]],
            record_type=e["relation_type"],
            relationships=[{"hyperedge_id": e["hyperedge_id"],
                            "relation_type": e["relation_type"],
                            "directed": e["directed"], "causal": e["causal"],
                            "members": e["members"], "evidence": e["evidence"]}],
            content=e["relation_type"], created_at=e.get("created_at"),
            record_version=e.get("version", 1),
            space={"space_id": "hypergraph-edge", "geometry": "hypergraph",
                   "model": "relational", "version": "1", "dim": None})
        return e

    def list_hyperedges(self, tenant="default"):
        return [self._edge_dict(r) for r in self.conn.execute(
            "SELECT * FROM hyperedges WHERE tenant_id=? ORDER BY created_at", (tenant,)).fetchall()]

    def _edges_for_entity(self, entity_id, tenant, as_of=None, causal_only=False):
        rows = self.conn.execute("""SELECT h.* FROM hyperedges h
            JOIN hyperedge_members m ON m.hyperedge_id=h.hyperedge_id
            WHERE m.entity_id=? AND h.tenant_id=?""", (entity_id, tenant)).fetchall()
        edges = [self._edge_dict(r) for r in rows]
        if causal_only: edges = [e for e in edges if e["causal"]]
        if as_of:
            edges = [e for e in edges if (not e["valid_from"] or str(e["valid_from"]) <= str(as_of))
                     and (not e["valid_until"] or str(as_of) <= str(e["valid_until"]))]
        return edges

    def traverse(self, entity_id, tenant="default", max_depth=3, budget=200, as_of=None, causal_only=False):
        """BFS with depth limit, cycle detection (visited set), resource budget."""
        self.get_entity(entity_id, tenant)
        max_depth = max(0, min(int(max_depth), 6)); budget = max(1, min(int(budget), 5000))
        visited, frontier, nodes, edges_out, truncated = {entity_id}, [entity_id], [], [], False
        depth_of = {entity_id: 0}
        for depth in range(max_depth):
            nxt = []
            for eid in frontier:
                for edge in self._edges_for_entity(eid, tenant, as_of, causal_only):
                    if len(edges_out) >= budget: truncated = True; break
                    if edge["hyperedge_id"] not in {e["hyperedge_id"] for e in edges_out}:
                        edges_out.append(edge)
                    for m in edge["members"]:
                        if m["entity_id"] not in visited:
                            if len(visited) >= budget: truncated = True; continue
                            visited.add(m["entity_id"]); depth_of[m["entity_id"]] = depth+1
                            nxt.append(m["entity_id"])
            frontier = nxt
            if not frontier: break
        for eid in visited:
            try:
                e = self.get_entity(eid, tenant); e["depth"] = depth_of[eid]; nodes.append(e)
            except NotFoundError: pass
        return {"root": entity_id, "max_depth": max_depth, "budget": budget,
                "truncated": truncated, "nodes": sorted(nodes, key=lambda n: n["depth"]),
                "hyperedges": edges_out}

    def causal_path(self, source_id, target_id, tenant="default", max_depth=6):
        """Directed causal path: follow cause->effect member roles."""
        self.get_entity(source_id, tenant); self.get_entity(target_id, tenant)
        queue, parent = [source_id], {source_id: None}
        for _ in range(max_depth):
            nxt = []
            for eid in queue:
                for edge in self._edges_for_entity(eid, tenant, causal_only=True):
                    causes = [m["entity_id"] for m in edge["members"] if m["role"] in ("cause","source","agent")]
                    effects = [m["entity_id"] for m in edge["members"] if m["role"] in ("effect","target","patient")]
                    if eid in causes:
                        for eff in effects:
                            if eff not in parent:
                                parent[eff] = (eid, edge["hyperedge_id"]); nxt.append(eff)
            queue = nxt
            if target_id in parent: break
        if target_id not in parent:
            return {"found": False, "source": source_id, "target": target_id, "path": []}
        path, cur = [], target_id
        while cur is not None:
            step = parent[cur]
            path.append({"entity_id": cur, "via_hyperedge": step[1] if step else None})
            cur = step[0] if step else None
        return {"found": True, "source": source_id, "target": target_id, "path": list(reversed(path))}

    # ---------------- tensors (supported) ----------------
    def store_tensor(self, payload: dict, tenant="default", actor="system"):
        data = payload.get("data")
        if data is None: raise ValidationError("data: required")
        representation = payload.get("representation", "dense")
        shape = tensor_mod.validate_rectangular(data)
        stored, compression = data, {}
        if representation == "sparse":
            stored = tensor_mod.to_sparse(data, shape)
            compression = {"nnz": stored["nnz"], "density": stored["nnz"]/max(1, math.prod(shape))}
        elif representation == "int8":
            stored = tensor_mod.quantize_int8(data)
            compression = {"rmse": stored["rmse"], "compression_ratio": stored["compression_ratio"]}
        elif representation == "low_rank":
            if len(shape) != 2: raise ValidationError("low_rank representation requires a matrix")
            lr = tensor_mod.low_rank_approx(data, int(payload.get("rank", 1)))
            stored = {"rank": lr["rank"], "components": lr["components"]}
            compression = {"rmse": lr["rmse"], "compression_ratio": lr["compression_ratio"],
                           "frobenius_error": lr["frobenius_error"]}
        elif representation != "dense":
            raise ValidationError(f"unknown representation '{representation}'")
        tid = payload.get("tensor_id") or new_id("ten_")
        integrity = tensor_mod.integrity_hash(data)
        with self._lock:
            exists = self.conn.execute("SELECT version, created_at FROM tensors WHERE tensor_id=?", (tid,)).fetchone()
            version = exists["version"]+1 if exists else 1
            created = exists["created_at"] if exists else now_iso()
            # same canonical envelope; compression appends derivation, never strips
            env = env_mod.build_generic_envelope(
                "tensor", tid, tenant_id=tenant, domain_id=payload.get("domain_id"),
                epistemic_status=payload.get("epistemic_status", "UNKNOWN"),
                confidence=payload.get("confidence"),
                provenance=payload.get("provenance") or {},
                valid_from=payload.get("valid_from"), valid_until=payload.get("valid_until"),
                recorded_at=created, entity_ids=payload.get("entity_ids") or [],
                record_type=f"tensor:{representation}",
                abstraction=payload.get("abstraction", "instance"),
                memory_layer=payload.get("layer", 3),
                importance=payload.get("importance", 0.5),
                acl=payload.get("acl") or {"tenant_id": tenant, "visibility": "tenant"},
                record_version=version, content=canonical_json(data),
                created_at=created, updated_at=now_iso(),
                space={"space_id": f"tensor:{representation}", "geometry": "tensor",
                       "model": representation, "version": "1",
                       "dim": int(math.prod(shape)) if shape else 0},
                derivation_event=({"event": "tensor_compression",
                                   "representation": representation,
                                   "compression": compression, "at": now_iso()}
                                  if representation != "dense" else None))
            self.conn.execute("INSERT OR REPLACE INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, tenant, payload.get("domain_id"), payload.get("name","tensor"),
                 canonical_json(list(shape)), representation, canonical_json(stored),
                 canonical_json(payload.get("coordinates") or {}), canonical_json(compression),
                 canonical_json(payload.get("provenance") or {}), integrity, version,
                 created, canonical_json(env)))
            self._audit(tenant, actor, "tensor.store", {"tensor_id": tid, "representation": representation})
            self.conn.commit()
        return self.query_tensor(tid, tenant=tenant)

    def query_tensor(self, tensor_id, slices=None, tenant="default"):
        row = self.conn.execute("SELECT * FROM tensors WHERE tensor_id=? AND tenant_id=?",
                                (tensor_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"tensor '{tensor_id}' not found")
        t = dict(row)
        for f in ("shape","coordinates","compression","provenance"): t[f] = json.loads(t[f] or "{}")
        stored = json.loads(t.pop("data"))
        rep = t["representation"]
        if rep == "dense": data = stored
        elif rep == "sparse": data = tensor_mod.from_sparse(stored)
        elif rep == "int8": data = tensor_mod.dequantize_int8(stored)
        elif rep == "low_rank":
            comps = stored["components"]; rows, cols = t["shape"]
            data = [[sum(c["sigma"]*c["u"][i]*c["v"][j] for c in comps) for j in range(cols)] for i in range(rows)]
        else: data = stored
        t["reconstruction_rmse_vs_original"] = None  # original not retained for compressed reps; rmse in compression
        if slices: data = tensor_mod.slice_tensor(data, slices)
        t["data"] = data
        t["experimental"] = False  # promoted v0.5.0; key kept for API compat
        t["status"] = "supported"
        # envelope returns intact through quantization/low-rank/slicing
        meta = t.pop("metadata", None)
        if meta:
            t["metadata_envelope"] = json.loads(meta)
            t["metadata_hash"] = t["metadata_envelope"].get("metadata_hash")
        return t


    # ---------------- HDC bindings (supported, v0.5.0) ----------------
    def store_hdc_binding(self, payload: dict, tenant="default", actor="system"):
        from . import hdc as hdc_mod
        role_filler = payload.get("role_filler") or {}
        if not role_filler: raise ValidationError("role_filler: required")
        dim = int(payload.get("dim", 2048)); seed = int(payload.get("seed", 42))
        space = hdc_mod.HypervectorSpace(dim=dim, seed=seed)
        record_id = payload.get("record_id")
        if record_id:
            rec = self.get_record(record_id, tenant)
            env = rec["metadata_envelope"]
        else:
            env = env_mod.build_generic_envelope(
                "hdc_binding", payload.get("binding_id") or "pending",
                tenant_id=tenant, domain_id=payload.get("domain_id"),
                epistemic_status=payload.get("epistemic_status", "UNKNOWN"),
                provenance=payload.get("provenance") or {},
                entity_ids=list(role_filler.values()),
                content=canonical_json(role_filler))
        binding = hdc_mod.encode_record_with_envelope(space, role_filler, env)
        bid = payload.get("binding_id") or new_id("hdc_")
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO hdc_bindings VALUES(?,?,?,?,?,?,?,?,?,?)",
                (bid, tenant, record_id, dim, seed, canonical_json(role_filler),
                 canonical_json(binding["vector"]),
                 canonical_json(binding["metadata_envelope"]),
                 binding["metadata_hash"], now_iso()))
            self._audit(tenant, actor, "hdc.store", {"binding_id": bid})
            self.conn.commit()
        return self.get_hdc_binding(bid, tenant)

    def get_hdc_binding(self, binding_id, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM hdc_bindings WHERE binding_id=? AND tenant_id=?",
            (binding_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"hdc binding '{binding_id}' not found")
        b = dict(row)
        b["role_filler"] = json.loads(b["role_filler"])
        b["vector"] = json.loads(b["vector"])
        b["metadata_envelope"] = json.loads(b.pop("metadata"))
        b["status"] = "supported"
        return b

    def query_hdc(self, payload: dict, tenant="default"):
        from . import hdc as hdc_mod
        binding = self.get_hdc_binding(payload.get("binding_id", ""), tenant)
        space = hdc_mod.HypervectorSpace(dim=binding["dim"], seed=binding["seed"])
        candidates = payload.get("candidates") or list(binding["role_filler"].values())
        role = payload.get("role")
        if role:
            result = hdc_mod.unbind_filler_with_envelope(
                space, binding, role, candidates)
        else:
            result = hdc_mod.cleanup_with_envelope(space, binding, candidates)
        result["binding_id"] = binding["binding_id"]
        return result

    # ---------------- routing examples / traces / counts ----------------
    def add_routing_example(self, query, domain_id, tenant="default", consent=False):
        with self._lock:
            self.conn.execute("INSERT INTO routing_examples(tenant_id,query,domain_id,consent,created_at) VALUES(?,?,?,?,?)",
                              (tenant, query, domain_id, 1 if consent else 0, now_iso())); self.conn.commit()
    def routing_examples(self, tenant="default"):
        return [dict(r) for r in self.conn.execute(
            "SELECT query, domain_id FROM routing_examples WHERE tenant_id=?", (tenant,)).fetchall()]
    def save_trace(self, trace_id, tenant, query, trace):
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO retrieval_traces VALUES(?,?,?,?,?)",
                              (trace_id, tenant, query, canonical_json(trace), now_iso())); self.conn.commit()
    def get_trace(self, trace_id, tenant="default"):
        row = self.conn.execute("SELECT trace FROM retrieval_traces WHERE trace_id=? AND tenant_id=?",
                                (trace_id, tenant)).fetchone()
        if not row: raise NotFoundError("trace not found")
        return json.loads(row["trace"])
    def counts(self, tenant="default"):
        out = {}
        for table in ("domains","records","entities","hyperedges","tensors","embeddings","audit_log"):
            out[table] = self.conn.execute(
                f"SELECT COUNT(*) c FROM {table} WHERE tenant_id=?", (tenant,)).fetchone()["c"]
        return out

    def backup_to(self, dest_path: str):
        dest = sqlite3.connect(dest_path)
        with self._lock: self.conn.backup(dest)
        dest.close(); return {"backup": dest_path, "sha256": sha256_hex(open(dest_path,'rb').read())}

def seed_demo(store: Store, tenant="default"):
    """Deterministic demo/benchmark dataset across domains."""
    store.seed_domains(tenant)
    ents = {}
    for eid, name, dom, etype in [
        ("app_a","Application A","software_engineering","application"),
        ("dep_x","Dependency X","software_engineering","package"),
        ("vuln_1","CVE-2026-12345","cybersecurity","vulnerability"),
        ("advisory_1","Security Advisory SA-1","cybersecurity","advisory"),
        ("pendulum","Pendulum","physics","system"),
        ("gravity","Gravity","physics","force"),
        ("photosynthesis","Photosynthesis","biology","pathway"),
        ("sunlight","Sunlight","biology","energy_source"),
        ("statute_1","Example Data Act","legal_regulatory","statute"),
    ]:
        ents[eid] = store.create_entity({"entity_id": eid, "name": name, "domain_id": dom, "entity_type": etype}, tenant)
    records = [
      {"domain_id":"software_engineering","record_type":"dependency","entity_ids":["app_a","dep_x"],
       "content":"Application A depends on Dependency X version 2.4 for request parsing.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"lockfile","source_type":"manifest"},
       "attributes":{"subject":"app_a","predicate":"depends_on","value":"dep_x@2.4",
                     "dependencies":[{"name":"dep_x","version":"2.4"}]}},
      {"domain_id":"cybersecurity","record_type":"vulnerability","entity_ids":["dep_x","vuln_1"],
       "content":"Dependency X version 2.4 contains CVE-2026-12345, a request parsing vulnerability enabling remote code execution.",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"SA-1","source_type":"security_advisory"},
       "attributes":{"cve":"CVE-2026-12345","affected_versions":"2.4","subject":"dep_x","predicate":"has_vulnerability","value":"CVE-2026-12345"}},
      {"domain_id":"cybersecurity","record_type":"advisory","entity_ids":["advisory_1","vuln_1"],
       "content":"Security Advisory SA-1 confirms the Dependency X vulnerability and recommends upgrading to version 2.5.",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"SA-1","source_type":"security_advisory"},
       "attributes":{"subject":"dep_x","predicate":"fixed_in","value":"2.5"}},
      {"domain_id":"physics","record_type":"law","entity_ids":["pendulum","gravity"],
       "content":"A pendulum period depends on length and gravitational acceleration: T = 2*pi*sqrt(L/g).",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"mechanics-text","source_type":"textbook"},
       "attributes":{"lhs_unit":"s","rhs_unit":"s","subject":"pendulum","predicate":"period_formula","value":"2*pi*sqrt(L/g)"}},
      {"domain_id":"physics","record_type":"measurement","entity_ids":["gravity"],
       "content":"Gravitational acceleration at Earth surface measured as 9.81 meters per second squared.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"lab-1","source_type":"measurement"},
       "attributes":{"unit":"m/s^2","subject":"gravity","predicate":"acceleration","value":9.81}},
      {"domain_id":"biology","record_type":"pathway","entity_ids":["photosynthesis","sunlight"],
       "content":"Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plant cells.",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"bio-text","source_type":"textbook"},
       "attributes":{"subject":"photosynthesis","predicate":"produces","value":"glucose+oxygen"}},
      {"domain_id":"causal_reasoning","record_type":"causal_claim","entity_ids":["sunlight","photosynthesis"],
       "content":"Sunlight causes photosynthesis rate to increase because photons drive electron transport.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"bio-text","source_type":"textbook"},
       "attributes":{"direction":"cause_to_effect","mechanism":"photon-driven electron transport",
                     "subject":"sunlight","predicate":"causes","value":"photosynthesis_rate_increase"}},
      {"domain_id":"legal_regulatory","record_type":"statute","entity_ids":["statute_1"],
       "content":"The Example Data Act requires breach notification within 72 hours in the Example jurisdiction.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"gazette-1","source_type":"primary_source"},
       "valid_from":"2025-01-01",
       "attributes":{"jurisdiction":"Example","citation":"Example Data Act s.4","uncertainty":"example dataset",
                     "subject":"statute_1","predicate":"notification_hours","value":72}},
      {"domain_id":"formal_mathematics","record_type":"theorem",
       "content":"The sum of angles in a Euclidean triangle equals pi radians; proof by parallel line construction.",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"geometry-text","source_type":"textbook"},
       "attributes":{"proof_state":"proven","subject":"triangle","predicate":"angle_sum","value":"pi"}},
      {"domain_id":"temporal_reasoning","record_type":"event","entity_ids":["advisory_1"],
       "content":"Security Advisory SA-1 was published after the Dependency X 2.4 release and before the 2.5 fix.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"SA-1","source_type":"security_advisory"},
       "valid_from":"2026-01-15","valid_until":"2026-03-01",
       "attributes":{"starts":"2026-01-15","ends":"2026-03-01","subject":"advisory_1","predicate":"published","value":"2026-01-15"}},
      {"domain_id":"general_knowledge","record_type":"fact",
       "content":"Brooklyn is a borough of New York City located on Long Island.",
       "epistemic_status":"OBSERVED","provenance":{"source_id":"atlas","source_type":"reference"},
       "attributes":{"subject":"brooklyn","predicate":"located_on","value":"long_island"}},
      {"domain_id":"computer_science","record_type":"algorithm",
       "content":"Breadth-first search explores a graph level by level using a queue and visits each vertex once.",
       "epistemic_status":"VERIFIED","provenance":{"source_id":"algorithms-text","source_type":"textbook"},
       "attributes":{"subject":"bfs","predicate":"data_structure","value":"queue"}},
    ]
    created = [store.create_record(r, tenant) for r in records]
    store.create_hyperedge({"relation_type":"vulnerability_chain","directed":True,"causal":True,
        "domain_id":"cybersecurity","epistemic_status":"VERIFIED",
        "provenance":{"source_id":"SA-1"},
        "members":[{"entity_id":"dep_x","role":"cause"},{"entity_id":"vuln_1","role":"effect"},
                   {"entity_id":"app_a","role":"affected"},{"entity_id":"advisory_1","role":"evidence"}]}, tenant)
    store.create_hyperedge({"relation_type":"enables","directed":True,"causal":True,
        "domain_id":"causal_reasoning","epistemic_status":"OBSERVED",
        "members":[{"entity_id":"sunlight","role":"cause"},{"entity_id":"photosynthesis","role":"effect"}]}, tenant)
    store.create_hyperedge({"relation_type":"governed_by","directed":True,"causal":False,
        "domain_id":"physics","epistemic_status":"VERIFIED",
        "members":[{"entity_id":"gravity","role":"cause"},{"entity_id":"pendulum","role":"effect"}]}, tenant)
    return {"domains": len(domain_mod.SEED_DOMAINS), "entities": len(ents),
            "records": len(created), "hyperedges": 3}
