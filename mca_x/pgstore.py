"""PostgreSQL + pgvector backend (v0.3.0) — implemented, not just SQL.

Same store interface the API/retrieval/orchestrator use against SQLite:
domains, typed records with envelope-carrying embedding rows, hypergraph,
tensors, traces, audit. Vector similarity for the 64-dim built-in spaces
runs in pgvector (HNSW cosine) with metadata filters in SQL; other spaces
score in-process from vector_json with the same SQL filters. Requires the
optional extra: pip install 'mca-x[postgres]' (psycopg). Integration tests
are gated on DATABASE_URL (skip locally, run in CI with a pgvector
service). SQLite remains the labelled single-node profile.
"""
from __future__ import annotations
import json, math, os, threading
from datetime import date, datetime
from . import domains as domain_mod
from . import embeddings as emb
from . import envelope as env_mod
from . import tensors as tensor_mod
from .util import (EPISTEMIC_STATUSES, NotFoundError, ValidationError,
                   canonical_json, new_id, now_iso)

MIGRATIONS_DIR = os.environ.get(
    "MCA_X_MIGRATIONS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "database", "postgres"))


def _psycopg():
    try:
        import psycopg
        from psycopg.rows import dict_row
        from psycopg.types.json import Jsonb
        return psycopg, dict_row, Jsonb
    except ImportError:
        raise ValidationError("Postgres backend needs the optional extra: "
                              "pip install 'mca-x[postgres]'")


def apply_migrations(database_url: str, migrations_dir: str | None = None) -> list[str]:
    """Apply database/postgres/*.sql in order, recording each once."""
    psycopg, _dict_row, _Jsonb = _psycopg()
    directory = migrations_dir or MIGRATIONS_DIR
    applied = []
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                        "(name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())")
            done = {r[0] for r in cur.execute("SELECT name FROM schema_migrations")}
            for name in sorted(os.listdir(directory)):
                if not name.endswith(".sql") or name in done:
                    continue
                with open(os.path.join(directory, name)) as f:
                    cur.execute(f.read())
                cur.execute("INSERT INTO schema_migrations(name) VALUES (%s)", (name,))
                applied.append(name)
        conn.commit()
    return applied


def _iso(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


class PgStore:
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

    backend_name = "postgres+pgvector"

    def __init__(self, database_url: str, migrate: bool = True):
        psycopg, dict_row, Jsonb = _psycopg()
        self._Jsonb = Jsonb
        self.database_url = database_url
        if migrate:
            apply_migrations(database_url)
        self.conn = psycopg.connect(database_url, row_factory=dict_row)
        self._lock = threading.RLock()
        self._cache = {}

    def close(self):
        self.conn.close()

    def ping(self) -> bool:
        try:
            with self._lock:
                self.conn.execute("SELECT 1").fetchone()
                self.conn.rollback()
            return True
        except Exception:
            try: self.conn.rollback()
            except Exception: pass
            return False

    def _invalidate(self):
        self._cache.clear()

    def _audit(self, tenant, actor, action, detail, trace_id=""):
        self._invalidate()
        self.conn.execute(
            "INSERT INTO audit_log(ts,tenant_id,actor,action,detail,trace_id) "
            "VALUES (now(),%s,%s,%s,%s,%s)",
            (tenant, actor, action, self._Jsonb(detail), trace_id))

    def audit_log(self, tenant="default", limit=100):
        rows = self.conn.execute(
            "SELECT * FROM audit_log WHERE tenant_id=%s ORDER BY id DESC LIMIT %s",
            (tenant, limit)).fetchall()
        self.conn.rollback()
        return [{k: _iso(v) for k, v in r.items()} for r in rows]

    # ---------------- domains ----------------
    def seed_domains(self, tenant="default"):
        for d in domain_mod.SEED_DOMAINS:
            self.upsert_domain(d, tenant=tenant, _seed=True)
        return len(domain_mod.SEED_DOMAINS)

    def upsert_domain(self, definition, tenant="default", actor="system", _seed=False):
        errors = domain_mod.validate_domain_definition(definition)
        if errors:
            raise ValidationError("; ".join(errors))
        d = dict(definition)
        d.setdefault("schema_version", "1.0")
        for f, default in [("ontology", {}), ("type_definitions", {}), ("valid_values", {}),
                           ("permitted_operations", ["create_record", "search", "validate"]),
                           ("required_evidence", []), ("validation_rules", []),
                           ("contradiction_rules", []), ("temporal_semantics", "as-of"),
                           ("cross_domain_compatibility", []), ("keywords", [])]:
            d.setdefault(f, default)
        with self._lock:
            self.conn.execute(
                "INSERT INTO domains VALUES (%s,%s,%s,%s,now()) "
                "ON CONFLICT (domain_id,version,tenant_id) DO UPDATE SET definition=EXCLUDED.definition",
                (d["domain_id"], str(d["schema_version"]), tenant, self._Jsonb(d)))
            self._invalidate()
            if not _seed:
                self._audit(tenant, actor, "domain.upsert", {"domain_id": d["domain_id"]})
            self.conn.commit()
        return d

    def get_domain(self, domain_id, tenant="default"):
        row = self.conn.execute(
            "SELECT definition FROM domains WHERE domain_id=%s AND tenant_id=%s "
            "ORDER BY version DESC LIMIT 1", (domain_id, tenant)).fetchone()
        self.conn.rollback()
        if not row and tenant != "default":
            return self.get_domain(domain_id, "default")
        if not row:
            raise NotFoundError(f"domain '{domain_id}' not found")
        return row["definition"]

    def list_domains(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT definition FROM domains WHERE tenant_id=%s ORDER BY domain_id, version",
            (tenant,)).fetchall()
        self.conn.rollback()
        if not rows and tenant != "default":
            return self.list_domains("default")
        latest = {}
        for r in rows:
            latest[r["definition"]["domain_id"]] = r["definition"]
        return [latest[k] for k in sorted(latest)]

    def validate_against_domain(self, domain_id, record, tenant="default"):
        domain = self.get_domain(domain_id, tenant)
        errors = domain_mod.validate_record(domain, record)
        return {"domain_id": domain_id, "valid": not errors, "errors": errors,
                "schema_version": domain.get("schema_version")}

    # ---------------- records + envelope vectors ----------------
    def _upsert_embedding_row(self, rec, space, vector, env):
        prov, temporal = env.get("provenance") or {}, env.get("temporal") or {}
        vec64 = vector if len(vector) == 64 else None
        self.conn.execute(
            """INSERT INTO embeddings(record_id,tenant_id,space_id,geometry,model,
                 space_version,dim,embedding,vector_json,metadata,metadata_hash,
                 domain_id,epistemic_status,valid_from,valid_until,source_id,
                 archived,content_hash,record_version,stale,created_at,updated_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,FALSE,now(),now())
               ON CONFLICT (record_id,space_id) DO UPDATE SET
                 tenant_id=EXCLUDED.tenant_id, geometry=EXCLUDED.geometry,
                 model=EXCLUDED.model, space_version=EXCLUDED.space_version,
                 dim=EXCLUDED.dim, embedding=EXCLUDED.embedding,
                 vector_json=EXCLUDED.vector_json, metadata=EXCLUDED.metadata,
                 metadata_hash=EXCLUDED.metadata_hash, domain_id=EXCLUDED.domain_id,
                 epistemic_status=EXCLUDED.epistemic_status,
                 valid_from=EXCLUDED.valid_from, valid_until=EXCLUDED.valid_until,
                 source_id=EXCLUDED.source_id, archived=EXCLUDED.archived,
                 content_hash=EXCLUDED.content_hash,
                 record_version=EXCLUDED.record_version, stale=FALSE,
                 updated_at=now()""",
            (rec["record_id"], rec.get("tenant_id", "default"), space["space_id"],
             space.get("geometry"), space.get("model"), str(space.get("version", "1")),
             space.get("dim", len(vector)),
             ("[" + ",".join(repr(float(x)) for x in vec64) + "]") if vec64 else None,
             self._Jsonb(vector), self._Jsonb(env), env["metadata_hash"],
             env.get("domain_id"), env.get("epistemic_status"),
             temporal.get("valid_from"), temporal.get("valid_until"),
             prov.get("source_id"), bool(env.get("archived")),
             env.get("content_hash"), env.get("record_version")))

    @staticmethod
    def _supplied_envelope_ok(item, rec):
        env = item.get("metadata_envelope") or {}
        return (not env_mod.verify_envelope(env)
                and env.get("record_id") == rec.get("record_id")
                and env.get("content_hash") == env_mod.content_hash(rec.get("content", "")))

    def _sync_embeddings(self, rec, supplied=None):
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
                self._upsert_embedding_row(rec, e["space"], e["vector"],
                                           env_mod.build_envelope(rec, e["space"]))
        supplied_trained = False
        for item in supplied_by_space.values():
            if item.get("vector") and self._supplied_envelope_ok(item, rec):
                self._upsert_embedding_row(rec, item["space"], item["vector"],
                                           item["metadata_envelope"])
                supplied_trained = True
        if not supplied_trained:
            try:
                adapter = emb.embedding_adapter_from_env()
                if adapter is not None:
                    item = adapter.embed_one(rec["content"], rec)
                    self._upsert_embedding_row(rec, item["space"], item["vector"],
                                               item["metadata_envelope"])
            except Exception:
                pass

    def create_record(self, record, tenant="default", actor="system"):
        domain_id = record.get("domain_id")
        if not domain_id:
            raise ValidationError("domain_id: required")
        domain = self.get_domain(domain_id, tenant)
        rec = dict(record)
        supplied = rec.pop("embeddings", None) or rec.pop("metadata_embeddings", None)
        single = rec.pop("metadata_envelope", None)
        if single and not supplied:
            supplied = [{"space": single.get("embedding_space"),
                         "vector": rec.pop("embedding_vector", None),
                         "metadata_envelope": single}]
        rec.pop("embedding_vector", None)
        rec.setdefault("record_type", "note")
        rec.setdefault("epistemic_status", "UNKNOWN")
        rec.setdefault("confidence", None)
        rec.setdefault("entity_ids", []); rec.setdefault("attributes", {})
        rec.setdefault("provenance", {}); rec.setdefault("relationships", [])
        rec.setdefault("schema_version", domain.get("schema_version", "1.0"))
        rec.setdefault("acl", {"tenant_id": tenant, "visibility": "tenant"})
        rec.setdefault("layer", 3); rec.setdefault("importance", 0.5)
        rec.setdefault("dimensions", {})
        dims = rec["dimensions"]
        dims.setdefault("semantic", {"domain_id": domain_id})
        dims.setdefault("temporal", {"valid_from": rec.get("valid_from"),
                                     "valid_until": rec.get("valid_until")})
        dims.setdefault("relational", {"entity_ids": rec["entity_ids"],
                                       "relationships": rec["relationships"]})
        dims.setdefault("causal", (rec["attributes"] or {}).get("causal", {}))
        dims.setdefault("epistemic", {"status": rec["epistemic_status"],
                                       "confidence": rec["confidence"]})
        dims.setdefault("abstraction", (rec["attributes"] or {}).get("abstraction", "instance"))
        errors = domain_mod.validate_record(domain, rec)
        if errors:
            raise ValidationError("; ".join(errors))
        record_id = rec.get("record_id") or new_id()
        ts = now_iso()
        with self._lock:
            exists = self.conn.execute(
                "SELECT version, created_at, provenance FROM records WHERE record_id=%s",
                (record_id,)).fetchone()
            version = exists["version"] + 1 if exists else 1
            if exists and not supplied:
                prov = dict(rec.get("provenance") or {})
                prior = (exists["provenance"] or {}).get("derivation") or []
                prov["derivation"] = list(prov.get("derivation") or prior) + [
                    {"event": "record_update", "previous_version": exists["version"],
                     "actor": actor, "at": ts}]
                rec["provenance"] = prov
            rec.update({"record_id": record_id, "tenant_id": tenant, "version": version,
                        "created_at": rec.get("created_at") or
                        (_iso(exists["created_at"]) if exists else ts),
                        "updated_at": ts,
                        "embedding_ref": {"space_id": "euclidean-hash-v1",
                                          "spaces": ["euclidean-hash-v1", "poincare-hash-v1"]}})
            legacy = emb.embed(rec["content"], "euclidean-hash-v1")
            self.conn.execute(
                """INSERT INTO records(record_id,tenant_id,domain_id,record_type,content,
                     entity_ids,dimensions,attributes,epistemic_status,confidence,
                     provenance,relationships,schema_version,acl,layer,importance,
                     valid_from,valid_until,archived,version,created_at,updated_at,
                     embedding,superseded_by)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s)
                   ON CONFLICT (record_id) DO UPDATE SET
                     tenant_id=EXCLUDED.tenant_id, domain_id=EXCLUDED.domain_id,
                     record_type=EXCLUDED.record_type, content=EXCLUDED.content,
                     entity_ids=EXCLUDED.entity_ids, dimensions=EXCLUDED.dimensions,
                     attributes=EXCLUDED.attributes,
                     epistemic_status=EXCLUDED.epistemic_status,
                     confidence=EXCLUDED.confidence, provenance=EXCLUDED.provenance,
                     relationships=EXCLUDED.relationships,
                     schema_version=EXCLUDED.schema_version, acl=EXCLUDED.acl,
                     layer=EXCLUDED.layer, importance=EXCLUDED.importance,
                     valid_from=EXCLUDED.valid_from, valid_until=EXCLUDED.valid_until,
                     archived=EXCLUDED.archived, version=EXCLUDED.version,
                     updated_at=EXCLUDED.updated_at, embedding=EXCLUDED.embedding,
                     superseded_by=EXCLUDED.superseded_by""",
                (record_id, tenant, domain_id, rec["record_type"], rec["content"],
                 self._Jsonb(rec["entity_ids"]), self._Jsonb(dims),
                 self._Jsonb(rec["attributes"]), rec["epistemic_status"],
                 rec["confidence"], self._Jsonb(rec["provenance"]),
                 self._Jsonb(rec["relationships"]), str(rec["schema_version"]),
                 self._Jsonb(rec["acl"]), rec["layer"], float(rec["importance"]),
                 rec.get("valid_from"), rec.get("valid_until"),
                 bool(rec.get("archived")), version, rec["created_at"], ts,
                 "[" + ",".join(repr(float(x)) for x in legacy["vector"]) + "]",
                 rec.get("superseded_by")))
            self.conn.execute(
                "INSERT INTO record_versions VALUES (%s,%s,%s,now()) "
                "ON CONFLICT (record_id,version) DO UPDATE SET snapshot=EXCLUDED.snapshot",
                (record_id, version, self._Jsonb(rec)))
            self._sync_embeddings(rec, supplied)
            self._audit(tenant, actor, "memory.create",
                        {"record_id": record_id, "domain_id": domain_id})
            self.conn.commit()
        return self.get_record(record_id, tenant)

    def _row_to_record(self, row):
        r = {k: _iso(v) for k, v in row.items()}
        for f in ("entity_ids", "dimensions", "attributes", "provenance",
                  "relationships", "acl"):
            if isinstance(r.get(f), str):
                r[f] = json.loads(r[f])
            r[f] = r.get(f) if r.get(f) is not None else ([] if f in
                     ("entity_ids", "relationships") else {})
        r["embedding_ref"] = {"space_id": "euclidean-hash-v1",
                              "spaces": ["euclidean-hash-v1", "poincare-hash-v1"]}
        r.pop("embedding", None)
        r["archived"] = bool(r["archived"])
        for f in ("valid_from", "valid_until"):
            if r.get(f) and "T" in str(r[f]):
                r[f] = str(r[f])[:10]
        return r

    def get_record(self, record_id, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM records WHERE record_id=%s AND tenant_id=%s",
            (record_id, tenant)).fetchone()
        self.conn.rollback()
        if not row:
            raise NotFoundError(f"record '{record_id}' not found")
        rec = self._row_to_record(row)
        env = self.get_envelope(record_id, tenant=tenant)
        if env:
            rec["metadata_envelope"] = env
        return rec

    def list_records(self, tenant="default", domain_ids=None,
                     include_archived=False, limit=10000):
        key = ("records", tenant, tuple(domain_ids) if domain_ids else None,
               include_archived, limit)
        if key in self._cache:
            return [dict(r) for r in self._cache[key]]
        q = "SELECT * FROM records WHERE tenant_id=%s"
        args = [tenant]
        if not include_archived:
            q += " AND archived=FALSE"
        if domain_ids:
            q += " AND domain_id = ANY(%s)"; args.append(list(domain_ids))
        q += " ORDER BY created_at LIMIT %s"; args.append(limit)
        out = [self._row_to_record(r) for r in self.conn.execute(q, args).fetchall()]
        self.conn.rollback()
        self._cache[key] = out
        return [dict(r) for r in out]

    def update_record(self, record_id, changes, tenant="default", actor="system"):
        rec = self.get_record(record_id, tenant)
        rec.pop("metadata_envelope", None)
        rec.update(changes); rec["record_id"] = record_id
        return self.create_record(rec, tenant=tenant, actor=actor)

    def set_epistemic_status(self, record_id, status, tenant="default", actor="system"):
        if status not in EPISTEMIC_STATUSES:
            raise ValidationError("epistemic_status: invalid")
        return self.update_record(record_id, {"epistemic_status": status}, tenant, actor)

    def mark_contradicted(self, record_id, tenant="default", actor="system"):
        return self.set_epistemic_status(record_id, "CONTRADICTED", tenant, actor)

    def archive_record(self, record_id, tenant="default", actor="system"):
        return self.update_record(record_id, {"archived": True, "layer": 5}, tenant, actor)

    def supersede_record(self, old_id, new_record, tenant="default", actor="system"):
        new = self.create_record(new_record, tenant=tenant, actor=actor)
        old = self.get_record(old_id, tenant); old.pop("metadata_envelope", None)
        prov = dict(old.get("provenance") or {})
        prov["derivation"] = list(prov.get("derivation") or []) + [
            {"event": "superseded", "superseded_by": new["record_id"], "at": now_iso()}]
        from datetime import date as _date
        old.update({"valid_until": old.get("valid_until") or _date.today().isoformat(),
                    "superseded_by": new["record_id"], "archived": True,
                    "provenance": prov})
        return {"new_record": new,
                "superseded_record": self.create_record(old, tenant=tenant, actor=actor)}

    def delete_record(self, record_id, tenant="default", actor="system"):
        self.get_record(record_id, tenant)
        with self._lock:
            self.conn.execute("DELETE FROM embeddings WHERE record_id=%s AND tenant_id=%s",
                              (record_id, tenant))
            self.conn.execute("DELETE FROM record_versions WHERE record_id=%s", (record_id,))
            self.conn.execute("DELETE FROM records WHERE record_id=%s AND tenant_id=%s",
                              (record_id, tenant))
            self._audit(tenant, actor, "memory.delete", {"record_id": record_id})
            self.conn.commit()
        return {"deleted": record_id}

    # ---------------- embedding rows / vector search ----------------
    def embedding_rows(self, tenant="default", space_id="euclidean-hash-v1",
                       include_archived=False, include_stale=False):
        q = "SELECT * FROM embeddings WHERE tenant_id=%s AND space_id=%s"
        args = [tenant, space_id]
        if not include_archived:
            q += " AND archived=FALSE"
        if not include_stale:
            q += " AND stale=FALSE"
        out = []
        for r in self.conn.execute(q, args).fetchall():
            d = {k: _iso(v) for k, v in r.items()}
            d["vector"] = d.pop("vector_json")
            d["metadata_envelope"] = d.pop("metadata")
            d.pop("embedding", None)
            d["space"] = d["metadata_envelope"].get("embedding_space") or {
                "space_id": d["space_id"], "geometry": d["geometry"],
                "model": d["model"], "version": d["space_version"], "dim": d["dim"]}
            out.append(d)
        self.conn.rollback()
        return out

    def _embeddings_for(self, tenant, domain_ids=None):
        key = ("emb", tenant, tuple(domain_ids) if domain_ids else None)
        if key in self._cache:
            return self._cache[key]
        out = {}
        for row in self.embedding_rows(tenant):
            if domain_ids and row["domain_id"] not in domain_ids:
                continue
            env = row["metadata_envelope"]
            if env_mod.verify_envelope(env):
                continue
            out[row["record_id"]] = {"space": row["space"], "vector": row["vector"],
                                     "metadata_envelope": env,
                                     "metadata_hash": row["metadata_hash"]}
        self._cache[key] = out
        return out

    def get_envelope(self, record_id, space_id="euclidean-hash-v1", tenant="default"):
        row = self.conn.execute(
            "SELECT metadata FROM embeddings WHERE record_id=%s AND space_id=%s AND tenant_id=%s",
            (record_id, space_id, tenant)).fetchone()
        self.conn.rollback()
        return row["metadata"] if row else None

    def search_embeddings(self, query=None, vector=None, tenant="default",
                          space_id="euclidean-hash-v1", top_k=8, domain_ids=None,
                          epistemic_statuses=None, as_of=None, source_id=None,
                          include_contradicted=False, include_archived=False,
                          include_hypothetical=True) -> dict:
        """pgvector cosine similarity (64-dim spaces) with metadata filters
        in SQL; hits carry the full envelope + citation. Stale/tampered
        rows excluded and counted."""
        if vector is None:
            if not query:
                raise ValidationError("query or vector: required")
            q = emb.embed(query, space_id); vector = q["vector"]
        clauses = ["tenant_id=%s", "space_id=%s"]
        args = [tenant, space_id]
        if not include_archived:
            clauses.append("archived=FALSE")
        if domain_ids:
            clauses.append("domain_id = ANY(%s)"); args.append(list(domain_ids))
        if epistemic_statuses:
            clauses.append("epistemic_status = ANY(%s)"); args.append(list(epistemic_statuses))
        elif not include_contradicted:
            clauses.append("epistemic_status != 'CONTRADICTED'")
        if not include_hypothetical:
            clauses.append("epistemic_status != 'HYPOTHETICAL'")
        if source_id:
            clauses.append("source_id=%s"); args.append(source_id)
        if as_of:
            clauses.append("(valid_from IS NULL OR valid_from<=%s) "
                           "AND (valid_until IS NULL OR valid_until>=%s)")
            args += [as_of, as_of]
        where = " AND ".join(clauses)
        use_pgvector = len(vector) == 64
        if use_pgvector:
            vec_literal = "[" + ",".join(repr(float(x)) for x in vector) + "]"
            sql = (f"SELECT *, 1 - (embedding <=> %s::vector) AS pg_score "
                   f"FROM embeddings WHERE {where} AND embedding IS NOT NULL "
                   f"ORDER BY embedding <=> %s::vector LIMIT %s")
            rows = self.conn.execute(sql, [vec_literal] + args +
                                     [vec_literal, max(top_k * 4, top_k)]).fetchall()
        else:
            rows = self.conn.execute(
                f"SELECT * FROM embeddings WHERE {where}", args).fetchall()
        self.conn.rollback()
        hits, stale_excluded = [], 0
        for r in rows:
            env = r["metadata"]
            if r["stale"] or env_mod.verify_envelope(env) \
                    or env.get("content_hash") != r["content_hash"] \
                    or env.get("record_version") != r["record_version"]:
                stale_excluded += 1; continue
            if use_pgvector and r.get("pg_score") is not None:
                score = float(r["pg_score"])
                if (env.get("embedding_space") or {}).get("geometry") == "poincare":
                    score = 1.0 / (1.0 + emb.poincare_distance(vector, r["vector_json"]))
            else:
                score = emb.cosine(vector, r["vector_json"])
            hits.append({"record_id": r["record_id"], "score": round(score, 6),
                         "space_id": space_id, "metadata_envelope": env,
                         "metadata_hash": r["metadata_hash"],
                         "citation": env_mod.citation(env),
                         "epistemic_status": env["epistemic_status"],
                         "domain_id": env["domain_id"],
                         "provenance": env["provenance"], "temporal": env["temporal"]})
        hits.sort(key=lambda h: -h["score"])
        return {"space_id": space_id, "hits": hits[:top_k],
                "stale_excluded": stale_excluded, "backend": self.backend_name,
                "filters": {"domain_ids": domain_ids,
                            "epistemic_statuses": epistemic_statuses,
                            "as_of": as_of, "source_id": source_id,
                            "include_contradicted": include_contradicted,
                            "include_archived": include_archived}}

    def verify_embeddings(self, tenant="default"):
        stale, checked = [], 0
        with self._lock:
            rows = self.conn.execute(
                "SELECT e.record_id, e.space_id, e.metadata, e.content_hash, "
                "e.record_version, r.content, r.version FROM embeddings e "
                "LEFT JOIN records r ON r.record_id=e.record_id WHERE e.tenant_id=%s",
                (tenant,)).fetchall()
            for r in rows:
                checked += 1
                env = r["metadata"]
                bad = (bool(env_mod.verify_envelope(env)) or r["content"] is None
                       or env.get("content_hash") != env_mod.content_hash(r["content"] or "")
                       or env.get("record_version") != r["version"])
                self.conn.execute(
                    "UPDATE embeddings SET stale=%s WHERE record_id=%s AND space_id=%s",
                    (bad, r["record_id"], r["space_id"]))
                if bad:
                    stale.append({"record_id": r["record_id"], "space_id": r["space_id"]})
            self._invalidate(); self.conn.commit()
        return {"checked": checked, "stale": stale}

    # ---------------- contradictions / consolidation / export ----------------
    def detect_contradictions(self, tenant="default"):
        if ("contradictions", tenant) in self._cache:
            return list(self._cache[("contradictions", tenant)])
        contradictions, by_key = [], {}
        for r in self.list_records(tenant):
            a = r["attributes"] or {}
            if a.get("contradicts"):
                contradictions.append({"record_id": r["record_id"],
                                       "contradicts": a["contradicts"],
                                       "reason": "explicit negation"})
            subject, predicate = a.get("subject"), a.get("predicate")
            if subject and predicate and "value" in a:
                key = (r["domain_id"], subject, predicate)
                if key in by_key and by_key[key][1] != a["value"]:
                    contradictions.append(
                        {"record_id": r["record_id"], "contradicts": by_key[key][0],
                         "reason": f"conflicting values for {subject}.{predicate}: "
                                   f"{by_key[key][1]!r} vs {a['value']!r}"})
                else:
                    by_key[key] = (r["record_id"], a["value"])
        self._cache[("contradictions", tenant)] = contradictions
        return list(contradictions)

    def mark_contradictions(self, tenant="default", actor="system"):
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

    def consolidate(self, tenant="default", decay_half_life_days=365.0,
                    archive_below=0.05, actor="system"):
        import time as _time
        now, archived, decayed = _time.time(), [], 0
        for r in self.list_records(tenant, include_archived=True):
            if r["archived"] or r["layer"] >= 5:
                continue
            try:
                created = _time.mktime(_time.strptime(
                    str(r["created_at"])[:19], "%Y-%m-%dT%H:%M:%S"))
            except Exception:
                created = now
            effective = r["importance"] * (0.5 ** (max(0.0, (now - created) / 86400.0)
                                                   / decay_half_life_days))
            if effective < archive_below and r["epistemic_status"] != "VERIFIED":
                prov = dict(r.get("provenance") or {})
                prov["derivation"] = list(prov.get("derivation") or []) + [
                    {"event": "consolidation_archive",
                     "effective_importance": round(effective, 6), "at": now_iso()}]
                self.update_record(r["record_id"],
                                   {"archived": True, "layer": 5, "provenance": prov},
                                   tenant, actor)
                archived.append(r["record_id"])
            elif abs(effective - r["importance"]) > 1e-9:
                decayed += 1
        return {"archived": archived, "decayed_considered": decayed,
                "contradictions": self.detect_contradictions(tenant),
                "note": "Provenance preserved; consolidation archives, never deletes."}

    def export_tenant(self, tenant="default"):
        spaces = {r["space_id"] for r in self.conn.execute(
            "SELECT DISTINCT space_id FROM embeddings WHERE tenant_id=%s", (tenant,))}
        self.conn.rollback()
        embeddings = []
        for space_id in sorted(spaces):
            for row in self.embedding_rows(tenant, space_id, include_archived=True,
                                           include_stale=True):
                embeddings.append({"record_id": row["record_id"], "space": row["space"],
                                   "vector": row["vector"],
                                   "metadata_envelope": row["metadata_envelope"],
                                   "metadata_hash": row["metadata_hash"]})
        return {"tenant_id": tenant, "exported_at": now_iso(),
                "export_schema_version": "2", "domains": self.list_domains(tenant),
                "records": self.list_records(tenant, include_archived=True),
                "entities": self.list_entities(tenant),
                "hyperedges": self.list_hyperedges(tenant),
                "embeddings": embeddings, "tensors": self.list_tensors(tenant)}

    def import_tenant(self, data, tenant=None, actor="system"):
        tenant = tenant or data.get("tenant_id", "default")
        for d in data.get("domains") or []:
            self.upsert_domain(d, tenant=tenant, actor=actor)
        for e in data.get("entities") or []:
            self.create_entity({k: v for k, v in e.items()
                                if k not in ("metadata_envelope", "depth")},
                               tenant=tenant, actor=actor)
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
            self.create_hyperedge({k: v for k, v in edge.items()
                                   if k != "metadata_envelope"},
                                  tenant=tenant, actor=actor)
        return {"tenant_id": tenant, "records_imported": imported}

    # ---------------- hypergraph ----------------
    def create_entity(self, entity, tenant="default", actor="system"):
        if not entity.get("name"):
            raise ValidationError("name: required")
        status = entity.get("epistemic_status", "UNKNOWN")
        if status not in EPISTEMIC_STATUSES:
            raise ValidationError("epistemic_status: invalid")
        entity_id = entity.get("entity_id") or new_id("ent_")
        with self._lock:
            exists = self.conn.execute(
                "SELECT version, created_at FROM entities WHERE entity_id=%s AND tenant_id=%s",
                (entity_id, tenant)).fetchone()
            version = exists["version"] + 1 if exists else 1
            created = exists["created_at"] if exists else now_iso()
            self.conn.execute(
                """INSERT INTO entities(entity_id,tenant_id,domain_id,name,entity_type,
                     attributes,created_at,updated_at,version,epistemic_status,
                     provenance,valid_from,valid_until)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,now(),%s,%s,%s,%s,%s)
                   ON CONFLICT (entity_id) DO UPDATE SET
                     tenant_id=EXCLUDED.tenant_id, domain_id=EXCLUDED.domain_id,
                     name=EXCLUDED.name, entity_type=EXCLUDED.entity_type,
                     attributes=EXCLUDED.attributes, updated_at=now(),
                     version=EXCLUDED.version,
                     epistemic_status=EXCLUDED.epistemic_status,
                     provenance=EXCLUDED.provenance,
                     valid_from=EXCLUDED.valid_from, valid_until=EXCLUDED.valid_until""",
                (entity_id, tenant, entity.get("domain_id"), entity["name"],
                 entity.get("entity_type", "entity"),
                 self._Jsonb(entity.get("attributes") or {}), created, version,
                 status, self._Jsonb(entity.get("provenance") or {}),
                 entity.get("valid_from"), entity.get("valid_until")))
            self._audit(tenant, actor, "hypergraph.entity", {"entity_id": entity_id})
            self.conn.commit()
        return self.get_entity(entity_id, tenant)

    def _entity_dict(self, row):
        e = {k: _iso(v) for k, v in row.items()}
        e["attributes"] = e.get("attributes") or {}
        e["provenance"] = e.get("provenance") or {}
        e["metadata_envelope"] = env_mod.build_generic_envelope(
            "entity", e["entity_id"], tenant_id=e["tenant_id"],
            domain_id=e.get("domain_id"),
            epistemic_status=e.get("epistemic_status") or "UNKNOWN",
            provenance=e["provenance"], valid_from=_iso(e.get("valid_from")),
            valid_until=_iso(e.get("valid_until")), recorded_at=e.get("created_at"),
            entity_ids=[e["entity_id"]], record_type=e.get("entity_type"),
            content=e.get("name", ""), created_at=e.get("created_at"),
            updated_at=e.get("updated_at"), record_version=e.get("version", 1),
            space={"space_id": "hypergraph-entity", "geometry": "hypergraph",
                   "model": "relational", "version": "1", "dim": None})
        return e

    def get_entity(self, entity_id, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM entities WHERE entity_id=%s AND tenant_id=%s",
            (entity_id, tenant)).fetchone()
        self.conn.rollback()
        if not row:
            raise NotFoundError(f"entity '{entity_id}' not found")
        return self._entity_dict(row)

    def list_entities(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT * FROM entities WHERE tenant_id=%s ORDER BY name", (tenant,)).fetchall()
        self.conn.rollback()
        return [self._entity_dict(r) for r in rows]

    def create_hyperedge(self, edge, tenant="default", actor="system"):
        members = edge.get("members") or []
        if len(members) < 2:
            raise ValidationError("hyperedge requires at least 2 members (n-ary)")
        if not edge.get("relation_type"):
            raise ValidationError("relation_type: required")
        status = edge.get("epistemic_status", "UNKNOWN")
        if status not in EPISTEMIC_STATUSES:
            raise ValidationError("epistemic_status: invalid")
        for m in members:
            self.get_entity(m["entity_id"], tenant)
            if not m.get("role"):
                raise ValidationError("each member needs a role")
        vf, vu = edge.get("valid_from"), edge.get("valid_until")
        if vf and vu and str(vf) > str(vu):
            raise ValidationError("valid_from must be <= valid_until")
        hid = edge.get("hyperedge_id") or new_id("he_")
        with self._lock:
            exists = self.conn.execute(
                "SELECT version FROM hyperedges WHERE hyperedge_id=%s", (hid,)).fetchone()
            version = exists["version"] + 1 if exists else 1
            self.conn.execute(
                """INSERT INTO hyperedges VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now())
                   ON CONFLICT (hyperedge_id) DO UPDATE SET
                     tenant_id=EXCLUDED.tenant_id, domain_id=EXCLUDED.domain_id,
                     relation_type=EXCLUDED.relation_type, directed=EXCLUDED.directed,
                     causal=EXCLUDED.causal, epistemic_status=EXCLUDED.epistemic_status,
                     evidence=EXCLUDED.evidence, provenance=EXCLUDED.provenance,
                     valid_from=EXCLUDED.valid_from, valid_until=EXCLUDED.valid_until,
                     version=EXCLUDED.version""",
                (hid, tenant, edge.get("domain_id"), edge["relation_type"],
                 bool(edge.get("directed")), bool(edge.get("causal")), status,
                 self._Jsonb(edge.get("evidence") or []),
                 self._Jsonb(edge.get("provenance") or {}), vf, vu, version))
            self.conn.execute("DELETE FROM hyperedge_members WHERE hyperedge_id=%s", (hid,))
            for i, m in enumerate(members):
                self.conn.execute("INSERT INTO hyperedge_members VALUES (%s,%s,%s,%s)",
                                  (hid, m["entity_id"], m["role"], i))
            self._audit(tenant, actor, "hypergraph.hyperedge", {"hyperedge_id": hid})
            self.conn.commit()
        return self.get_hyperedge(hid, tenant)

    def _edge_dict(self, row):
        e = {k: _iso(v) for k, v in row.items()}
        e["directed"], e["causal"] = bool(e["directed"]), bool(e["causal"])
        e["evidence"] = e.get("evidence") or []
        e["provenance"] = e.get("provenance") or {}
        members = self.conn.execute(
            "SELECT entity_id, role, position FROM hyperedge_members "
            "WHERE hyperedge_id=%s ORDER BY position", (e["hyperedge_id"],)).fetchall()
        self.conn.rollback()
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

    def get_hyperedge(self, hyperedge_id, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM hyperedges WHERE hyperedge_id=%s AND tenant_id=%s",
            (hyperedge_id, tenant)).fetchone()
        self.conn.rollback()
        if not row:
            raise NotFoundError(f"hyperedge '{hyperedge_id}' not found")
        return self._edge_dict(row)

    def list_hyperedges(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT * FROM hyperedges WHERE tenant_id=%s ORDER BY created_at",
            (tenant,)).fetchall()
        self.conn.rollback()
        return [self._edge_dict(r) for r in rows]

    def _edges_for_entity(self, entity_id, tenant, as_of=None, causal_only=False):
        rows = self.conn.execute(
            "SELECT h.* FROM hyperedges h JOIN hyperedge_members m "
            "ON m.hyperedge_id=h.hyperedge_id WHERE m.entity_id=%s AND h.tenant_id=%s",
            (entity_id, tenant)).fetchall()
        self.conn.rollback()
        edges = [self._edge_dict(r) for r in rows]
        if causal_only:
            edges = [e for e in edges if e["causal"]]
        if as_of:
            edges = [e for e in edges
                     if (not e["valid_from"] or str(e["valid_from"])[:10] <= str(as_of))
                     and (not e["valid_until"] or str(as_of) <= str(e["valid_until"])[:10])]
        return edges

    def traverse(self, entity_id, tenant="default", max_depth=3, budget=200,
                 as_of=None, causal_only=False):
        self.get_entity(entity_id, tenant)
        max_depth = max(0, min(int(max_depth), 6))
        budget = max(1, min(int(budget), 5000))
        visited, frontier, nodes, edges_out, truncated = {entity_id}, [entity_id], [], [], False
        depth_of = {entity_id: 0}
        for depth in range(max_depth):
            nxt = []
            for eid in frontier:
                for edge in self._edges_for_entity(eid, tenant, as_of, causal_only):
                    if len(edges_out) >= budget:
                        truncated = True; break
                    if edge["hyperedge_id"] not in {e["hyperedge_id"] for e in edges_out}:
                        edges_out.append(edge)
                    for m in edge["members"]:
                        if m["entity_id"] not in visited:
                            if len(visited) >= budget:
                                truncated = True; continue
                            visited.add(m["entity_id"])
                            depth_of[m["entity_id"]] = depth + 1
                            nxt.append(m["entity_id"])
            frontier = nxt
            if not frontier:
                break
        for eid in visited:
            try:
                e = self.get_entity(eid, tenant)
                e["depth"] = depth_of[eid]; nodes.append(e)
            except NotFoundError:
                pass
        return {"root": entity_id, "max_depth": max_depth, "budget": budget,
                "truncated": truncated,
                "nodes": sorted(nodes, key=lambda n: n["depth"]),
                "hyperedges": edges_out}

    def causal_path(self, source_id, target_id, tenant="default", max_depth=6):
        self.get_entity(source_id, tenant); self.get_entity(target_id, tenant)
        queue, parent = [source_id], {source_id: None}
        for _ in range(max_depth):
            nxt = []
            for eid in queue:
                for edge in self._edges_for_entity(eid, tenant, causal_only=True):
                    causes = [m["entity_id"] for m in edge["members"]
                              if m["role"] in ("cause", "source", "agent")]
                    effects = [m["entity_id"] for m in edge["members"]
                               if m["role"] in ("effect", "target", "patient")]
                    if eid in causes:
                        for eff in effects:
                            if eff not in parent:
                                parent[eff] = (eid, edge["hyperedge_id"]); nxt.append(eff)
            queue = nxt
            if target_id in parent:
                break
        if target_id not in parent:
            return {"found": False, "source": source_id, "target": target_id, "path": []}
        path, cur = [], target_id
        while cur is not None:
            step = parent[cur]
            path.append({"entity_id": cur, "via_hyperedge": step[1] if step else None})
            cur = step[0] if step else None
        return {"found": True, "source": source_id, "target": target_id,
                "path": list(reversed(path))}

    # ---------------- tensors ----------------
    def store_tensor(self, payload, tenant="default", actor="system"):
        data = payload.get("data")
        if data is None:
            raise ValidationError("data: required")
        representation = payload.get("representation", "dense")
        shape = tensor_mod.validate_rectangular(data)
        stored, compression = data, {}
        if representation == "sparse":
            stored = tensor_mod.to_sparse(data, shape)
            compression = {"nnz": stored["nnz"],
                           "density": stored["nnz"] / max(1, math.prod(shape))}
        elif representation == "int8":
            stored = tensor_mod.quantize_int8(data)
            compression = {"rmse": stored["rmse"],
                           "compression_ratio": stored["compression_ratio"]}
        elif representation == "low_rank":
            if len(shape) != 2:
                raise ValidationError("low_rank representation requires a matrix")
            lr = tensor_mod.low_rank_approx(data, int(payload.get("rank", 1)))
            stored = {"rank": lr["rank"], "components": lr["components"]}
            compression = {"rmse": lr["rmse"],
                           "compression_ratio": lr["compression_ratio"],
                           "frobenius_error": lr["frobenius_error"]}
        elif representation != "dense":
            raise ValidationError(f"unknown representation '{representation}'")
        tid = payload.get("tensor_id") or new_id("ten_")
        integrity = tensor_mod.integrity_hash(data)
        with self._lock:
            exists = self.conn.execute(
                "SELECT version, created_at FROM tensors WHERE tensor_id=%s",
                (tid,)).fetchone()
            version = exists["version"] + 1 if exists else 1
            created = _iso(exists["created_at"]) if exists else now_iso()
            env = env_mod.build_generic_envelope(
                "tensor", tid, tenant_id=tenant, domain_id=payload.get("domain_id"),
                epistemic_status=payload.get("epistemic_status", "UNKNOWN"),
                confidence=payload.get("confidence"),
                provenance=payload.get("provenance") or {},
                valid_from=payload.get("valid_from"),
                valid_until=payload.get("valid_until"), recorded_at=created,
                entity_ids=payload.get("entity_ids") or [],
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
            self.conn.execute(
                """INSERT INTO tensors(tensor_id,tenant_id,domain_id,name,shape,
                     representation,data,coordinates,compression,provenance,
                     integrity,version,created_at,metadata)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (tensor_id) DO UPDATE SET
                     tenant_id=EXCLUDED.tenant_id, domain_id=EXCLUDED.domain_id,
                     name=EXCLUDED.name, shape=EXCLUDED.shape,
                     representation=EXCLUDED.representation, data=EXCLUDED.data,
                     coordinates=EXCLUDED.coordinates,
                     compression=EXCLUDED.compression,
                     provenance=EXCLUDED.provenance, integrity=EXCLUDED.integrity,
                     version=EXCLUDED.version, metadata=EXCLUDED.metadata""",
                (tid, tenant, payload.get("domain_id"), payload.get("name", "tensor"),
                 self._Jsonb(list(shape)), representation, self._Jsonb(stored),
                 self._Jsonb(payload.get("coordinates") or {}),
                 self._Jsonb(compression),
                 self._Jsonb(payload.get("provenance") or {}),
                 integrity, version, created, self._Jsonb(env)))
            self._audit(tenant, actor, "tensor.store",
                        {"tensor_id": tid, "representation": representation})
            self.conn.commit()
        return self.query_tensor(tid, tenant=tenant)

    def query_tensor(self, tensor_id, slices=None, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM tensors WHERE tensor_id=%s AND tenant_id=%s",
            (tensor_id, tenant)).fetchone()
        self.conn.rollback()
        if not row:
            raise NotFoundError(f"tensor '{tensor_id}' not found")
        t = {k: _iso(v) for k, v in row.items()}
        stored = t.pop("data")
        rep = t["representation"]
        if rep == "dense":
            data = stored
        elif rep == "sparse":
            data = tensor_mod.from_sparse(stored)
        elif rep == "int8":
            data = tensor_mod.dequantize_int8(stored)
        elif rep == "low_rank":
            comps = stored["components"]; rows, cols = t["shape"]
            data = [[sum(c["sigma"] * c["u"][i] * c["v"][j] for c in comps)
                     for j in range(cols)] for i in range(rows)]
        else:
            data = stored
        t["reconstruction_rmse_vs_original"] = None
        if slices:
            data = tensor_mod.slice_tensor(data, slices)
        t["data"] = data
        t["experimental"] = False  # promoted v0.5.0; key kept for API compat
        t["status"] = "supported"
        meta = t.pop("metadata", None)
        if meta:
            t["metadata_envelope"] = meta
            t["metadata_hash"] = meta.get("metadata_hash")
        return t

    def list_tensors(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT tensor_id FROM tensors WHERE tenant_id=%s", (tenant,)).fetchall()
        self.conn.rollback()
        return [self.query_tensor(r["tensor_id"], tenant=tenant) for r in rows]

    # ---------------- traces / routing / counts / backup ----------------

    # ---------------- HDC bindings (supported, v0.5.0) ----------------
    def store_hdc_binding(self, payload: dict, tenant="default", actor="system"):
        from . import hdc as hdc_mod
        role_filler = payload.get("role_filler") or {}
        if not role_filler: raise ValidationError("role_filler: required")
        dim = int(payload.get("dim", 2048)); seed = int(payload.get("seed", 42))
        space = hdc_mod.HypervectorSpace(dim=dim, seed=seed)
        record_id = payload.get("record_id")
        if record_id:
            env = self.get_record(record_id, tenant)["metadata_envelope"]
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
            self.conn.execute(
                "INSERT INTO hdc_bindings(binding_id,tenant_id,record_id,dim,seed,"
                "role_filler,vector,metadata,metadata_hash) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (binding_id) DO UPDATE SET role_filler=EXCLUDED.role_filler,"
                "vector=EXCLUDED.vector,metadata=EXCLUDED.metadata,"
                "metadata_hash=EXCLUDED.metadata_hash",
                (bid, tenant, record_id, dim, seed, canonical_json(role_filler),
                 canonical_json(binding["vector"]),
                 canonical_json(binding["metadata_envelope"]),
                 binding["metadata_hash"]))
            self._audit(tenant, actor, "hdc.store", {"binding_id": bid})
            self.conn.commit()
        return self.get_hdc_binding(bid, tenant)

    def get_hdc_binding(self, binding_id, tenant="default"):
        row = self.conn.execute(
            "SELECT * FROM hdc_bindings WHERE binding_id=%s AND tenant_id=%s",
            (binding_id, tenant)).fetchone()
        self.conn.rollback()
        if not row: raise NotFoundError(f"hdc binding '{binding_id}' not found")
        b = {k: _iso(v) for k, v in row.items()}
        b["metadata_envelope"] = b.pop("metadata")
        b["status"] = "supported"
        return b

    def query_hdc(self, payload: dict, tenant="default"):
        from . import hdc as hdc_mod
        binding = self.get_hdc_binding(payload.get("binding_id", ""), tenant)
        space = hdc_mod.HypervectorSpace(dim=binding["dim"], seed=binding["seed"])
        candidates = payload.get("candidates") or list(binding["role_filler"].values())
        role = payload.get("role")
        if role:
            result = hdc_mod.unbind_filler_with_envelope(space, binding, role, candidates)
        else:
            result = hdc_mod.cleanup_with_envelope(space, binding, candidates)
        result["binding_id"] = binding["binding_id"]
        return result

    def add_routing_example(self, query, domain_id, tenant="default", consent=False):
        with self._lock:
            self.conn.execute(
                "INSERT INTO routing_examples(tenant_id,query,domain_id,consent) VALUES (%s,%s,%s,%s)",
                (tenant, query, domain_id, bool(consent)))
            self.conn.commit()

    def routing_examples(self, tenant="default"):
        rows = self.conn.execute(
            "SELECT query, domain_id FROM routing_examples WHERE tenant_id=%s",
            (tenant,)).fetchall()
        self.conn.rollback()
        return [dict(r) for r in rows]

    def save_trace(self, trace_id, tenant, query, trace):
        with self._lock:
            self.conn.execute(
                "INSERT INTO retrieval_traces VALUES (%s,%s,%s,%s,now()) "
                "ON CONFLICT (trace_id) DO UPDATE SET trace=EXCLUDED.trace",
                (trace_id, tenant, query, self._Jsonb(trace)))
            self.conn.commit()

    def get_trace(self, trace_id, tenant="default"):
        row = self.conn.execute(
            "SELECT trace FROM retrieval_traces WHERE trace_id=%s AND tenant_id=%s",
            (trace_id, tenant)).fetchone()
        self.conn.rollback()
        if not row:
            raise NotFoundError("trace not found")
        return row["trace"]

    def record_versions(self, record_id, tenant="default"):
        self.get_record(record_id, tenant)
        rows = self.conn.execute(
            "SELECT version, changed_at FROM record_versions WHERE record_id=%s "
            "ORDER BY version", (record_id,)).fetchall()
        self.conn.rollback()
        return [{k: _iso(v) for k, v in r.items()} for r in rows]

    def counts(self, tenant="default"):
        out = {}
        for table in ("domains", "records", "entities", "hyperedges",
                      "tensors", "embeddings", "audit_log"):
            out[table] = self.conn.execute(
                f"SELECT COUNT(*) AS c FROM {table} WHERE tenant_id=%s",
                (tenant,)).fetchone()["c"]
        self.conn.rollback()
        return out

    def backup_to(self, dest_path):
        raise ValidationError("Postgres backup uses pg_dump — see scripts/backup.sh "
                              "and docs/DEPLOYMENT.md")
