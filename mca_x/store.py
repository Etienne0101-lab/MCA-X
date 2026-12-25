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
  version INTEGER DEFAULT 1, created_at TEXT, updated_at TEXT, embedding TEXT);
CREATE INDEX IF NOT EXISTS idx_records_domain ON records(tenant_id, domain_id, archived);
CREATE TABLE IF NOT EXISTS record_versions(
  record_id TEXT, version INTEGER, snapshot TEXT, changed_at TEXT, PRIMARY KEY(record_id, version));
CREATE TABLE IF NOT EXISTS entities(
  entity_id TEXT PRIMARY KEY, tenant_id TEXT, domain_id TEXT, name TEXT, entity_type TEXT,
  attributes TEXT, created_at TEXT, updated_at TEXT, version INTEGER DEFAULT 1);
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
  integrity TEXT, version INTEGER DEFAULT 1, created_at TEXT);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, tenant_id TEXT, actor TEXT,
  action TEXT, detail TEXT, trace_id TEXT);
CREATE TABLE IF NOT EXISTS routing_examples(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, query TEXT, domain_id TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS retrieval_traces(
  trace_id TEXT PRIMARY KEY, tenant_id TEXT, query TEXT, trace TEXT, created_at TEXT);
"""

class Store:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._cache = {}  # read caches, invalidated on every write
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self): self.conn.close()
    def _invalidate(self): self._cache.clear()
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
            exists = self.conn.execute("SELECT version FROM records WHERE record_id=?", (record_id,)).fetchone()
            version = (exists["version"] + 1) if exists else 1
            rec.update({"record_id": record_id, "tenant_id": tenant, "version": version,
                        "created_at": rec.get("created_at") or ts, "updated_at": ts,
                        "embedding_ref": {"space_id": "euclidean-hash-v1"}})
            self.conn.execute("""INSERT OR REPLACE INTO records VALUES
              (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
              (record_id, tenant, domain_id, rec["record_type"], rec["content"],
               canonical_json(rec["entity_ids"]), canonical_json(dims), canonical_json(rec["attributes"]),
               rec["epistemic_status"], rec["confidence"], canonical_json(rec["provenance"]),
               canonical_json(rec["relationships"]), str(rec["schema_version"]), canonical_json(rec["acl"]),
               rec["layer"], float(rec["importance"]), rec.get("valid_from"), rec.get("valid_until"),
               1 if rec.get("archived") else 0, version, rec["created_at"], ts, canonical_json(embedding)))
            self.conn.execute("INSERT OR REPLACE INTO record_versions VALUES(?,?,?,?)",
                              (record_id, version, canonical_json(rec), ts))
            self._audit(tenant, actor, "memory.create", {"record_id": record_id, "domain_id": domain_id})
            self.conn.commit()
        return self.get_record(record_id, tenant)

    def _row_to_record(self, row):
        r = dict(row)
        for f in ("entity_ids","dimensions","attributes","provenance","relationships","acl"):
            r[f] = json.loads(r[f] or ("[]" if f in ("entity_ids","relationships") else "{}"))
        r["embedding_ref"] = {"space_id": "euclidean-hash-v1"}
        r.pop("embedding", None)
        r["archived"] = bool(r["archived"])
        return r

    def get_record(self, record_id, tenant="default"):
        row = self.conn.execute("SELECT * FROM records WHERE record_id=? AND tenant_id=?",
                                (record_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"record '{record_id}' not found")
        return self._row_to_record(row)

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
        key = ("emb", tenant, tuple(domain_ids) if domain_ids else None)
        if key in self._cache: return self._cache[key]
        q = "SELECT record_id, embedding FROM records WHERE tenant_id=? AND archived=0"
        args = [tenant]
        if domain_ids:
            q += f" AND domain_id IN ({','.join('?'*len(domain_ids))})"; args += list(domain_ids)
        out = {r["record_id"]: json.loads(r["embedding"]) for r in self.conn.execute(q, args).fetchall()}
        self._cache[key] = out
        return out

    def delete_record(self, record_id, tenant="default", actor="system"):
        self.get_record(record_id, tenant)
        with self._lock:
            self.conn.execute("DELETE FROM records WHERE record_id=? AND tenant_id=?", (record_id, tenant))
            self.conn.execute("DELETE FROM record_versions WHERE record_id=?", (record_id,))
            self._audit(tenant, actor, "memory.delete", {"record_id": record_id})
            self.conn.commit()
        return {"deleted": record_id}

    def export_tenant(self, tenant="default"):
        return {"tenant_id": tenant, "exported_at": now_iso(),
                "domains": self.list_domains(tenant),
                "records": self.list_records(tenant, include_archived=True),
                "entities": self.list_entities(tenant),
                "hyperedges": self.list_hyperedges(tenant)}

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
                    self.conn.execute("UPDATE records SET archived=1, layer=5 WHERE record_id=?", (r["record_id"],))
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
            self.conn.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?,?,?)",
                (entity_id, tenant, entity.get("domain_id"), entity["name"],
                 entity.get("entity_type","entity"), canonical_json(entity.get("attributes") or {}),
                 created, ts, version))
            self._audit(tenant, actor, "hypergraph.entity", {"entity_id": entity_id})
            self.conn.commit()
        return self.get_entity(entity_id, tenant)

    def get_entity(self, entity_id, tenant="default"):
        row = self.conn.execute("SELECT * FROM entities WHERE entity_id=? AND tenant_id=?",
                                (entity_id, tenant)).fetchone()
        if not row: raise NotFoundError(f"entity '{entity_id}' not found")
        e = dict(row); e["attributes"] = json.loads(e["attributes"] or "{}"); return e

    def list_entities(self, tenant="default"):
        out = []
        for r in self.conn.execute("SELECT * FROM entities WHERE tenant_id=? ORDER BY name", (tenant,)).fetchall():
            e = dict(r); e["attributes"] = json.loads(e["attributes"] or "{}"); out.append(e)
        return out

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

    # ---------------- tensors (experimental) ----------------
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
            exists = self.conn.execute("SELECT version FROM tensors WHERE tensor_id=?", (tid,)).fetchone()
            version = exists["version"]+1 if exists else 1
            self.conn.execute("INSERT OR REPLACE INTO tensors VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, tenant, payload.get("domain_id"), payload.get("name","tensor"),
                 canonical_json(list(shape)), representation, canonical_json(stored),
                 canonical_json(payload.get("coordinates") or {}), canonical_json(compression),
                 canonical_json(payload.get("provenance") or {}), integrity, version, now_iso()))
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
        t["experimental"] = True
        return t

    # ---------------- routing examples / traces / counts ----------------
    def add_routing_example(self, query, domain_id, tenant="default"):
        with self._lock:
            self.conn.execute("INSERT INTO routing_examples(tenant_id,query,domain_id,created_at) VALUES(?,?,?,?)",
                              (tenant, query, domain_id, now_iso())); self.conn.commit()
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
        for table in ("domains","records","entities","hyperedges","tensors","audit_log"):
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
