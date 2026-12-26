"""API gateway: stdlib http.server REST API (production-hardened v0.3.0).

Auth REQUIRED by default (fail-closed): API keys via env
MCA_X_API_KEYS="key:role:tenant,..." (only SHA-256 hashes retained).
Roles: reader < writer < admin. Auth is disabled ONLY via explicit
MCA_X_DEV_MODE=1 (local dev), loudly logged and reported by /health+/ready.
Startup env validation, structured JSON logging, request size/time limits,
CORS allowlist, security headers, graceful shutdown, /health (liveness)
vs /ready (DB + embedding provider), JSON + Prometheus metrics, SSE
streaming inference. TLS terminates at Caddy in the compose profile.
"""
from __future__ import annotations
import hashlib, json, os, re, threading, time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from . import __version__, embeddings as emb, hardware, inference, ingest as ingest_mod, orchestrator, retrieval
from .config import ConfigError, Settings, setup_logging
from .store import Store, seed_demo
from .util import AuthError, ForbiddenError, MCAError, RateLimitError, ValidationError, new_id

ROLE_RANK = {"reader": 1, "writer": 2, "admin": 3}

class Gateway:
    def __init__(self, store, settings: Settings | None = None):
        self.store = store
        self.settings = settings or Settings.from_env()
        self.logger = setup_logging(self.settings.log_level)
        self.dev_mode = self.settings.dev_mode
        self.auth_disabled = self.dev_mode  # backwards-compatible name
        self.keys = {hashlib.sha256(k.encode()).hexdigest(): v
                     for k, v in self.settings.api_keys.items()}
        self.rate_limit = self.settings.rate_limit_per_min
        for warning in self.settings.validate_startup():
            self.logger.warning(warning)
        provider = emb.provider_status()
        if not provider["production_semantic"]:
            self.logger.warning(provider["warning"])
        self._hits = defaultdict(deque)
        self.metrics = {"requests": 0, "errors": 0, "by_route": defaultdict(int),
                        "latency_ms_total": 0.0}
        self._lock = threading.Lock()

    def authenticate(self, headers) -> tuple[str, str]:
        if self.auth_disabled:
            return ("admin", headers.get("X-Tenant-Id", "default"))
        key = headers.get("X-API-Key") or ""
        auth = headers.get("Authorization", "")
        if not key and auth.lower().startswith("bearer "): key = auth[7:]
        if not key: raise AuthError("API key required (X-API-Key header)")
        entry = self.keys.get(hashlib.sha256(key.encode()).hexdigest())
        if not entry: raise AuthError("invalid API key")
        return entry

    def authorize(self, role: str, needed: str):
        if ROLE_RANK.get(role, 0) < ROLE_RANK[needed]:
            raise ForbiddenError(f"role '{role}' cannot perform this operation (needs {needed})")

    def rate_check(self, identity: str):
        now = time.time(); q = self._hits[identity]
        while q and q[0] < now - 60: q.popleft()
        if len(q) >= self.rate_limit: raise RateLimitError("rate limit exceeded")
        q.append(now)

    # ---- routing ----
    def handle(self, method: str, path: str, query: dict, body: dict, headers) -> tuple[int, object]:
        trace_id = new_id("req_")
        started = time.time()
        route = f"{method} {re.sub(r'/[0-9a-f-]{8,}', '/{id}', path)}"
        try:
            public = path in ("/api/v1/health", "/api/v1/ready",
                              "/api/v1/openapi.json", "/")
            role, tenant = ("reader", "default") if public else self.authenticate(headers)
            self.rate_check(tenant + ":" + role + ":" + (headers.get("X-Forwarded-For","local")))
            status, payload = self._dispatch(method, path, query, body or {}, role, tenant, trace_id)
            return status, payload
        except MCAError:
            with self._lock: self.metrics["errors"] += 1
            raise
        finally:
            with self._lock:
                self.metrics["requests"] += 1
                self.metrics["by_route"][route] += 1
                self.metrics["latency_ms_total"] += (time.time()-started)*1000

    def prometheus_metrics(self, tenant="default") -> str:
        m = self.metrics
        lines = [
            "# HELP mca_x_requests_total HTTP requests handled",
            "# TYPE mca_x_requests_total counter",
            f"mca_x_requests_total {m['requests']}",
            "# HELP mca_x_errors_total HTTP requests that raised an MCA-X error",
            "# TYPE mca_x_errors_total counter",
            f"mca_x_errors_total {m['errors']}",
            "# HELP mca_x_request_latency_ms_total Cumulative handler latency",
            "# TYPE mca_x_request_latency_ms_total counter",
            f"mca_x_request_latency_ms_total {m['latency_ms_total']:.3f}",
        ]
        for route, count in sorted(m["by_route"].items()):
            method, _, rpath = route.partition(" ")
            lines.append(f'mca_x_requests_by_route_total{{method="{method}",route="{rpath}"}} {count}')
        try:
            for table, count in self.store.counts(tenant).items():
                lines.append(f'mca_x_records{{table="{table}",tenant="{tenant}"}} {count}')
        except Exception:
            pass
        try:
            lines += self._fabric().prometheus_lines(tenant)
        except Exception:
            pass  # MXMF metrics are additive; never break /metrics
        provider = emb.provider_status()
        lines.append(f'mca_x_embedding_production_semantic {1 if provider["production_semantic"] else 0}')
        lines.append(f'mca_x_dev_mode {1 if self.dev_mode else 0}')
        return "\n".join(lines) + "\n"

    def _dispatch(self, method, path, query, body, role, tenant, trace_id):
        s = self.store
        def need(r): self.authorize(role, r)
        if method == "GET" and path in ("/", "/api/v1/health"):
            # liveness only: process is up. Readiness is /ready.
            return 200, {"status": "ok", "service": "mca-x", "version": __version__,
                         "dev_mode": self.dev_mode, "auth_disabled": self.auth_disabled,
                         "hardware": hardware.detect(), "counts": s.counts(tenant)}
        if method == "GET" and path == "/api/v1/ready":
            db_ok = s.ping()
            provider = emb.provider_status()
            ready = db_ok
            return (200 if ready else 503), {
                "status": "ready" if ready else "not_ready",
                "checks": {"database": "ok" if db_ok else "unreachable",
                           "backend": getattr(s, "backend_name", "sqlite"),
                           "embedding_provider": provider,
                           "dev_mode": self.dev_mode,
                           "auth_required": not self.dev_mode}}
        if method == "GET" and path == "/api/v1/openapi.json":
            return 200, openapi_document()
        if method == "GET" and path == "/api/v1/metrics/prometheus":
            need("reader"); return 200, self.prometheus_metrics(tenant)
        if method == "GET" and path == "/api/v1/metrics":
            need("reader")
            m = self.metrics
            return 200, {"requests": m["requests"], "errors": m["errors"],
                         "by_route": dict(m["by_route"]),
                         "avg_latency_ms": round(m["latency_ms_total"]/max(1, m["requests"]), 3),
                         "counts": s.counts(tenant), "tenant_id": tenant}
        if method == "GET" and path == "/api/v1/models":
            need("reader"); return 200, inference.health()
        if method == "POST" and path == "/api/v1/reasoning/plan":
            need("reader")
            return 200, orchestrator.plan(s, body.get("query",""), tenant, body.get("budget"))
        if method == "POST" and path == "/api/v1/reasoning/query":
            need("reader")
            if body.get("write_memory"): need("writer")
            return 200, orchestrator.query(s, body.get("query",""), tenant=tenant,
                model_id=body.get("model_id"), top_k=int(body.get("top_k", 8)),
                max_context_tokens=int(body.get("max_context_tokens", 2000)),
                write_memory=bool(body.get("write_memory")),
                output_schema=body.get("output_schema"), actor=role,
                routing_gate=self._routing_gate(s, tenant))
        if method == "POST" and path == "/api/v1/routing/examples":
            need("writer")
            from . import routing as routing_mod
            return 201, routing_mod.collect_example(
                s, body.get("query", ""), body.get("domain_id", ""),
                tenant=tenant, consent=bool(body.get("consent")))
        if method == "GET" and path == "/api/v1/routing/status":
            need("reader")
            gate = self._routing_gate(s, tenant)
            return 200, gate.status()
        if method == "POST" and path == "/api/v1/domains":
            need("writer"); return 201, s.upsert_domain(body, tenant=tenant, actor=role)
        if method == "GET" and path == "/api/v1/domains":
            need("reader"); return 200, {"domains": s.list_domains(tenant)}
        m = re.fullmatch(r"/api/v1/domains/([a-z0-9_]+)", path)
        if method == "GET" and m:
            need("reader"); return 200, s.get_domain(m.group(1), tenant)
        m = re.fullmatch(r"/api/v1/domains/([a-z0-9_]+)/validate", path)
        if method == "POST" and m:
            need("reader"); return 200, s.validate_against_domain(m.group(1), body, tenant)
        if method == "POST" and path == "/api/v1/memory/records":
            need("writer"); return 201, s.create_record(body, tenant=tenant, actor=role)
        if method == "GET" and path == "/api/v1/memory/records":
            # Additive (v0.5.0): edge sync pull. Records carry envelopes.
            need("reader")
            limit = min(int((query.get("limit") or ["200"])[0]), 1000)
            domain = (query.get("domain_id") or [None])[0]
            records = s.list_records(
                tenant, domain_ids=[domain] if domain else None)[:limit]
            for rec in records:
                env = s.get_envelope(rec["record_id"], tenant=tenant)
                if env: rec["metadata_envelope"] = env
            return 200, {"records": records, "total": len(records)}
        m = re.fullmatch(r"/api/v1/memory/records/([^/]+)", path)
        if method == "GET" and m:
            need("reader"); return 200, s.get_record(m.group(1), tenant)
        if method == "DELETE" and m:
            need("admin"); return 200, s.delete_record(m.group(1), tenant, actor=role)
        if method == "POST" and path == "/api/v1/memory/search":
            need("reader")
            return 200, retrieval.search(s, body.get("query",""), tenant=tenant,
                top_k=int(body.get("top_k", 8)), domain_ids=body.get("domain_ids"),
                as_of=body.get("as_of"), epistemic_statuses=body.get("epistemic_statuses"),
                expand_hypergraph=bool(body.get("expand_hypergraph", True)))
        if method == "POST" and path == "/api/v1/memory/consolidate":
            need("writer"); return 200, s.consolidate(tenant, actor=role)
        if method == "GET" and path == "/api/v1/memory/export":
            need("admin"); return 200, s.export_tenant(tenant)
        if method == "POST" and path == "/api/v1/hypergraph/entities":
            need("writer"); return 201, s.create_entity(body, tenant=tenant, actor=role)
        if method == "POST" and path == "/api/v1/hypergraph/hyperedges":
            need("writer"); return 201, s.create_hyperedge(body, tenant=tenant, actor=role)
        if method == "POST" and path == "/api/v1/hypergraph/traverse":
            need("reader")
            return 200, s.traverse(body.get("entity_id",""), tenant=tenant,
                max_depth=int(body.get("max_depth", 3)), budget=int(body.get("budget", 200)),
                as_of=body.get("as_of"), causal_only=bool(body.get("causal_only")))
        if method == "POST" and path == "/api/v1/hypergraph/causal-path":
            need("reader")
            return 200, s.causal_path(body.get("source_id",""), body.get("target_id",""), tenant=tenant)
        if method == "POST" and path == "/api/v1/embeddings/generate":
            need("reader")
            space = body.get("space_id") or emb.route_embedding(body.get("task","") or body.get("text",""))
            return 200, emb.embed(body.get("text",""), space)
        if method == "POST" and path == "/api/v1/embeddings/search":
            need("reader")
            return 200, retrieval.vector_search(
                s, query=body.get("query"), vector=body.get("vector"), tenant=tenant,
                space_id=body.get("space_id") or "euclidean-hash-v1",
                top_k=int(body.get("top_k", 8)),
                domain_ids=body.get("domain_ids") or ([body["domain_id"]] if body.get("domain_id") else None),
                epistemic_statuses=body.get("epistemic_statuses"),
                as_of=body.get("as_of"), source_id=body.get("source_id"),
                include_contradicted=bool(body.get("include_contradicted")),
                include_archived=bool(body.get("include_archived")),
                include_hypothetical=bool(body.get("include_hypothetical", True)))
        if method == "POST" and path == "/api/v1/ingest":
            need("writer")
            domain_id = body.get("domain_id", "general_knowledge")
            status = body.get("epistemic_status", "OBSERVED")
            if body.get("url"):
                return 201, ingest_mod.ingest_url(s, body["url"], domain_id, status,
                                                  tenant, actor=role)
            if body.get("text") is not None:
                return 201, ingest_mod.ingest_text(
                    s, body["text"], source_uri=body.get("source_uri", "api://text"),
                    source_type=body.get("source_type", "api_text"),
                    domain_id=domain_id, epistemic_status=status, tenant=tenant,
                    title=body.get("title", ""), actor=role)
            if body.get("path"):
                need("admin")  # server-side filesystem access is admin-only
                return 201, ingest_mod.ingest_path(s, body["path"], domain_id, status,
                                                   tenant, actor=role)
            raise ValidationError("ingest requires one of: url, text, path (admin)")
        m = re.fullmatch(r"/api/v1/memory/records/([^/]+)/(archive|epistemic)", path)
        if method == "POST" and m:
            need("writer")
            if m.group(2) == "archive":
                return 200, s.archive_record(m.group(1), tenant, actor=role)
            return 200, s.set_epistemic_status(m.group(1), body.get("epistemic_status", ""),
                                               tenant, actor=role)
        if method == "POST" and path == "/api/v1/tensors/store":
            need("writer")
            if (os.environ.get("MCA_X_TENSORS",
                    os.environ.get("MCA_X_EXPERIMENTAL_TENSORS", "1")).lower()
                    in ("0","false","no")):
                raise ForbiddenError("tensor memory disabled by MCA_X_TENSORS")
            return 201, s.store_tensor(body, tenant=tenant, actor=role)
        if method == "POST" and path == "/api/v1/tensors/query":
            need("reader")
            return 200, s.query_tensor(body.get("tensor_id",""), slices=body.get("slices"), tenant=tenant)
        if method == "POST" and path == "/api/v1/hdc/bindings":
            need("writer")
            if os.environ.get("MCA_X_HDC", "1").lower() in ("0","false","no"):
                raise ForbiddenError("HDC disabled by MCA_X_HDC")
            return 201, s.store_hdc_binding(body, tenant=tenant, actor=role)
        m = re.fullmatch(r"/api/v1/hdc/bindings/([^/]+)", path)
        if method == "GET" and m:
            need("reader"); return 200, s.get_hdc_binding(m.group(1), tenant)
        if method == "POST" and path == "/api/v1/hdc/query":
            need("reader"); return 200, s.query_hdc(body, tenant=tenant)
        if method == "POST" and path == "/api/v1/inference/generate":
            need("reader")
            messages = body.get("messages") or [{"role":"user","content":body.get("prompt","")}]
            return 200, inference.generate(messages, model_id=body.get("model_id"),
                                           context=body.get("context",""))
        if method == "POST" and path == "/api/v1/intersection":
            need("reader")
            from . import intersection as ix
            return 200, ix.build_intersection(s, body.get("domain_ids") or [], tenant, body.get("query",""))
        if method == "GET" and path.startswith("/api/v1/traces/"):
            need("reader"); return 200, s.get_trace(path.rsplit("/",1)[1], tenant)
        if method == "GET" and path == "/api/v1/audit":
            need("admin"); return 200, {"audit": s.audit_log(tenant)}
        # ---- MXMF Memory Fabric (v0.4.0, additive; existing APIs unchanged)
        if path.startswith("/api/v1/mxmf/"):
            return self._dispatch_mxmf(method, path, body, role, tenant)
        raise ValidationError(f"no route for {method} {path}")

    def _routing_gate(self, store, tenant):
        """Gate refreshed from consented examples on each use: cheap at
        example-set scale, and regression auto-disable is immediate."""
        from . import routing as routing_mod
        gate = getattr(self, "_gate", None)
        if gate is None:
            gate = routing_mod.RoutingGate()
            self._gate = gate
        gate.refresh_from_store(store, tenant)
        return gate

    def _fabric(self):
        fabric = getattr(self, "_mxmf_fabric", None)
        if fabric is None:
            from .mxmf import MemoryFabric
            fabric = MemoryFabric(
                self.store,
                profile=os.environ.get("MXMF_PROFILE", "BALANCED"),
                encrypt=os.environ.get("MXMF_ENCRYPT", "").lower()
                in ("1", "true", "yes"))
            self._mxmf_fabric = fabric
        return fabric

    def _dispatch_mxmf(self, method, path, body, role, tenant):
        import base64
        def need(r): self.authorize(role, r)
        fabric = self._fabric()
        if method == "GET" and path == "/api/v1/mxmf/codecs":
            need("reader")
            from .mxmf import codecs as mxmf_codecs
            return 200, {"codecs": mxmf_codecs.registry_report(),
                         "profiles": mxmf_codecs.PROFILES}
        if method == "GET" and path == "/api/v1/mxmf/metrics":
            need("reader"); return 200, fabric.metrics(tenant)
        if method == "POST" and path == "/api/v1/mxmf/objects":
            need("writer")
            if body.get("data_b64") is not None:
                data = base64.b64decode(body["data_b64"])
            elif body.get("text") is not None:
                data = body["text"].encode()
            else:
                raise ValidationError("mxmf object requires text or data_b64")
            return 201, fabric.put(
                data, tenant=tenant, actor=role,
                data_type=body.get("data_type", "bytes"),
                codec=body.get("codec"), tier=body.get("tier"),
                use_dictionary=bool(body.get("use_dictionary")),
                domain_id=body.get("domain_id"),
                memory_type=body.get("memory_type", "semantic"),
                fidelity=body.get("fidelity", "exact"),
                canonical=bool(body.get("canonical", True)),
                importance=float(body.get("importance", 0.5)),
                retention=body.get("retention", "standard"),
                provenance=body.get("provenance"),
                epistemic_status=body.get("epistemic_status", "UNKNOWN"),
                entity_ids=body.get("entity_ids"))
        if method == "GET" and path == "/api/v1/mxmf/objects":
            need("reader")
            return 200, {"objects": fabric.list_objects(tenant)}
        m = re.fullmatch(r"/api/v1/mxmf/objects/([^/]+)", path)
        if method == "GET" and m:
            need("reader")
            result = fabric.get(m.group(1), tenant, actor=role)
            return 200, {"object": result["object"],
                         "data_b64": base64.b64encode(result["data"]).decode(),
                         "citation": result["citation"],
                         "tier": result["tier"], "codec": result["codec"]}
        if method == "DELETE" and m:
            need("admin"); return 200, fabric.delete_object(
                m.group(1), tenant, actor=role)
        m = re.fullmatch(r"/api/v1/mxmf/objects/([^/]+)/tier", path)
        if method == "POST" and m:
            need("writer")
            return 200, fabric.move_tier(m.group(1), body.get("tier", ""),
                                         tenant, actor=role)
        if method == "POST" and path == "/api/v1/mxmf/search":
            need("reader")
            return 200, {"objects": fabric.search_manifest(
                tenant, domain_id=body.get("domain_id"),
                entity_id=body.get("entity_id"),
                epistemic_status=body.get("epistemic_status"),
                memory_type=body.get("memory_type"), text=body.get("text"),
                as_of=body.get("as_of"),
                limit=int(body.get("limit", 50)))}
        if method == "POST" and path == "/api/v1/mxmf/consolidate":
            need("writer"); return 200, fabric.consolidate(
                tenant, actor=role,
                train_dictionary=bool(body.get("train_dictionary")))
        if method == "GET" and path == "/api/v1/mxmf/dictionary":
            need("reader"); return 200, fabric.dictionary_report(tenant)
        if method == "POST" and path == "/api/v1/mxmf/dictionary/train":
            need("writer"); return 200, fabric.train_dictionary(
                tenant, max_bytes=int(body.get("max_bytes", 65536)),
                actor=role)
        if method == "POST" and path == "/api/v1/mxmf/dictionary/prune":
            need("writer"); return 200, fabric.prune_dictionary(
                tenant, max_bytes=body.get("max_bytes"),
                min_fitness_bits=body.get("min_fitness_bits"), actor=role)
        if method == "POST" and path == "/api/v1/mxmf/archive-record":
            need("writer")
            return 201, fabric.archive_record(body.get("record_id", ""),
                                              tenant, actor=role,
                                              tier=body.get("tier", "T2"))
        if method == "POST" and path == "/api/v1/mxmf/predict":
            need("reader")
            return 200, fabric.predict(tenant, body.get("context_domain"),
                                       body.get("budget"))
        raise ValidationError(f"no route for {method} {path}")

def openapi_document() -> dict:
    paths = {}
    for p, methods in [
        ("/api/v1/reasoning/query",["post"]),("/api/v1/reasoning/plan",["post"]),
        ("/api/v1/routing/examples",["post"]),("/api/v1/routing/status",["get"]),
        ("/api/v1/domains",["get","post"]),("/api/v1/domains/{domain_id}",["get"]),
        ("/api/v1/domains/{domain_id}/validate",["post"]),
        ("/api/v1/memory/records",["get","post"]),("/api/v1/memory/records/{record_id}",["get","delete"]),
        ("/api/v1/memory/search",["post"]),("/api/v1/memory/consolidate",["post"]),
        ("/api/v1/memory/export",["get"]),
        ("/api/v1/hypergraph/entities",["post"]),("/api/v1/hypergraph/hyperedges",["post"]),
        ("/api/v1/hypergraph/traverse",["post"]),("/api/v1/hypergraph/causal-path",["post"]),
        ("/api/v1/embeddings/generate",["post"]),("/api/v1/embeddings/search",["post"]),
        ("/api/v1/ingest",["post"]),
        ("/api/v1/memory/records/{record_id}/archive",["post"]),
        ("/api/v1/memory/records/{record_id}/epistemic",["post"]),
        ("/api/v1/tensors/store",["post"]),("/api/v1/tensors/query",["post"]),
        ("/api/v1/hdc/bindings",["post"]),("/api/v1/hdc/bindings/{binding_id}",["get"]),
        ("/api/v1/hdc/query",["post"]),
        ("/api/v1/inference/generate",["post"]),("/api/v1/intersection",["post"]),
        ("/api/v1/models",["get"]),("/api/v1/health",["get"]),("/api/v1/ready",["get"]),
        ("/api/v1/metrics",["get"]),("/api/v1/metrics/prometheus",["get"]),
        ("/api/v1/traces/{trace_id}",["get"]),("/api/v1/audit",["get"]),
        ("/api/v1/mxmf/objects",["get","post"]),
        ("/api/v1/mxmf/objects/{object_id}",["get","delete"]),
        ("/api/v1/mxmf/objects/{object_id}/tier",["post"]),
        ("/api/v1/mxmf/search",["post"]),("/api/v1/mxmf/consolidate",["post"]),
        ("/api/v1/mxmf/archive-record",["post"]),
        ("/api/v1/mxmf/predict",["post"]),("/api/v1/mxmf/codecs",["get"]),
        ("/api/v1/mxmf/dictionary",["get"]),
        ("/api/v1/mxmf/dictionary/train",["post"]),
        ("/api/v1/mxmf/dictionary/prune",["post"]),
        ("/api/v1/mxmf/metrics",["get"]),
    ]:
        paths[p] = {m: {"summary": f"{m.upper()} {p}", "responses": {"200": {"description": "OK"}},
                        "security": [{"apiKey": []}]} for m in methods}
    return {"openapi": "3.1.0",
            "info": {"title": "MCA-X API", "version": __version__,
                     "description": "Multidimensional Cognitive Architecture. Auth: X-API-Key header (roles reader/writer/admin, tenant-scoped)."},
            "paths": paths,
            "components": {"securitySchemes": {"apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}}}

def make_server(host="127.0.0.1", port=8765, db_path="mca_x.db", seed=False,
                store=None, settings: Settings | None = None):
    settings = settings or Settings.from_env()
    settings.validate_startup()  # fail closed before binding a socket
    if store is None:
        if settings.database_url:
            from .pgstore import PgStore
            store = PgStore(settings.database_url)
        else:
            store = Store(db_path)
    if seed and store.counts()["records"] == 0:
        seed_demo(store)
    elif store.counts()["domains"] == 0:
        store.seed_domains()
    gateway = Gateway(store, settings)
    logger = gateway.logger
    if settings.dev_mode:
        logger.warning("MCA_X_DEV_MODE=1: AUTHENTICATION DISABLED (dev only)")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = settings.request_timeout_secs
        def log_message(self, *a): pass
        def _cors_origin(self):
            origin = self.headers.get("Origin", "")
            return origin if origin and origin in settings.cors_origins else None
        def _security_headers(self, trace=""):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'")
            origin = self._cors_origin()
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            if trace: self.send_header("X-Trace-Id", trace)
        def do_OPTIONS(self):
            origin = self._cors_origin()
            if not origin:
                return self._send(403, {"error": "origin not in MCA_X_CORS_ORIGINS allowlist"})
            self.send_response(204)
            self._security_headers()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization, X-Tenant-Id")
            self.send_header("Content-Length", "0")
            self.end_headers()
        def _handle(self, method):
            started = time.time()
            parsed = urlparse(self.path)
            trace = new_id("req_")
            length = int(self.headers.get("Content-Length") or 0)
            if length > settings.max_body_bytes:
                return self._send(413, {"error": f"request body exceeds MCA_X_MAX_BODY_BYTES "
                                                 f"({settings.max_body_bytes})", "trace_id": trace}, trace)
            raw = self.rfile.read(length) if length else b""
            body = {}
            if raw:
                try: body = json.loads(raw.decode())
                except Exception:
                    return self._send(400, {"error": "invalid JSON body", "trace_id": trace}, trace)
            status = 500
            try:
                if method == "POST" and parsed.path == "/api/v1/inference/generate" \
                        and body.get("stream"):
                    status = self._stream_inference(body, trace)
                    return
                status, payload = gateway.handle(method, parsed.path,
                    parse_qs(parsed.query), body, self.headers)
                if isinstance(payload, str):  # Prometheus text
                    return self._send_text(status, payload, trace)
                if isinstance(payload, dict): payload.setdefault("trace_id", trace)
                self._send(status, payload, trace)
            except MCAError as e:
                status = e.status
                self._send(e.status, {"error": str(e), "trace_id": trace}, trace)
            except Exception as e:
                logger.exception("unhandled error", extra={"trace_id": trace})
                self._send(500, {"error": f"{type(e).__name__}: {e}", "trace_id": trace}, trace)
            finally:
                logger.info("request", extra={
                    "method": method, "path": parsed.path, "status": status,
                    "latency_ms": round((time.time() - started) * 1000, 2),
                    "trace_id": trace})
        def _stream_inference(self, body, trace):
            role, tenant = gateway.authenticate(self.headers)
            gateway.authorize(role, "reader")
            gateway.rate_check(tenant + ":" + role + ":stream")
            messages = body.get("messages") or [{"role": "user", "content": body.get("prompt", "")}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self._security_headers(trace)
            self.end_headers()
            try:
                for event in inference.generate_stream(
                        messages, model_id=body.get("model_id"),
                        context=body.get("context", "")):
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return 200
        def _send(self, status, payload, trace=""):
            data = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._security_headers(trace)
            self.end_headers(); self.wfile.write(data)
        def _send_text(self, status, text, trace=""):
            data = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._security_headers(trace)
            self.end_headers(); self.wfile.write(data)
        def do_GET(self): self._handle("GET")
        def do_POST(self): self._handle("POST")
        def do_DELETE(self): self._handle("DELETE")
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.gateway = gateway; server.store = store; server.settings = settings
    return server

def serve(host="127.0.0.1", port=8765, db_path="mca_x.db", seed=False):
    import signal, threading
    settings = Settings.from_env()
    try:
        settings.validate_startup()
    except ConfigError as e:
        setup_logging().error(f"startup refused: {e}")
        raise SystemExit(2)
    server = make_server(host, port, db_path, seed, settings=settings)
    logger = server.gateway.logger
    logger.info(f"MCA-X listening on http://{host}:{server.server_address[1]} "
                f"(dev_mode={settings.dev_mode}, backend="
                f"{'postgres' if settings.database_url else 'sqlite'})")
    def _shutdown(signum, frame):
        logger.info(f"signal {signum}: graceful shutdown")
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        server.serve_forever()
    finally:
        server.server_close()
