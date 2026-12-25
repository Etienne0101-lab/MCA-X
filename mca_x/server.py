"""API gateway: stdlib http.server REST API.

Auth: API keys via env MCA_X_API_KEYS="key:role:tenant,key2:reader:tenant2"
(only SHA-256 hashes retained in memory). Roles: reader < writer < admin.
Auth is disabled ONLY via explicit MCA_X_AUTH_DISABLED=1 (local dev/tests),
which grants admin on tenant 'default' and is reported by /health.
Rate limiting, tenant isolation, request tracing, audit log, metrics.
TLS terminates at the reverse proxy in the compose profile.
"""
from __future__ import annotations
import hashlib, json, os, re, threading, time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from . import __version__, embeddings as emb, hardware, inference, orchestrator, retrieval
from .store import Store, seed_demo
from .util import AuthError, ForbiddenError, MCAError, RateLimitError, ValidationError, new_id

ROLE_RANK = {"reader": 1, "writer": 2, "admin": 3}

class Gateway:
    def __init__(self, store: Store):
        self.store = store
        self.auth_disabled = os.environ.get("MCA_X_AUTH_DISABLED", "").lower() in ("1","true","yes")
        self.keys = {}  # sha256(key) -> (role, tenant)
        for entry in os.environ.get("MCA_X_API_KEYS", "").split(","):
            parts = entry.strip().split(":")
            if len(parts) == 3 and parts[0]:
                self.keys[hashlib.sha256(parts[0].encode()).hexdigest()] = (parts[1], parts[2])
        self.rate_limit = int(os.environ.get("MCA_X_RATE_LIMIT_PER_MIN", "240"))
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
            public = path in ("/api/v1/health", "/api/v1/openapi.json", "/")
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

    def _dispatch(self, method, path, query, body, role, tenant, trace_id):
        s = self.store
        def need(r): self.authorize(role, r)
        if method == "GET" and path in ("/", "/api/v1/health"):
            return 200, {"status": "ok", "service": "mca-x", "version": __version__,
                         "auth_disabled": self.auth_disabled,
                         "hardware": hardware.detect(),
                         "counts": s.counts(tenant) if not self.auth_disabled or True else {}}
        if method == "GET" and path == "/api/v1/openapi.json":
            return 200, openapi_document()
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
                output_schema=body.get("output_schema"), actor=role)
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
        if method == "POST" and path == "/api/v1/tensors/store":
            need("writer")
            if os.environ.get("MCA_X_EXPERIMENTAL_TENSORS", "1").lower() in ("0","false","no"):
                raise ForbiddenError("tensor memory disabled by MCA_X_EXPERIMENTAL_TENSORS")
            return 201, s.store_tensor(body, tenant=tenant, actor=role)
        if method == "POST" and path == "/api/v1/tensors/query":
            need("reader")
            return 200, s.query_tensor(body.get("tensor_id",""), slices=body.get("slices"), tenant=tenant)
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
        raise ValidationError(f"no route for {method} {path}")

def openapi_document() -> dict:
    paths = {}
    for p, methods in [
        ("/api/v1/reasoning/query",["post"]),("/api/v1/reasoning/plan",["post"]),
        ("/api/v1/domains",["get","post"]),("/api/v1/domains/{domain_id}",["get"]),
        ("/api/v1/domains/{domain_id}/validate",["post"]),
        ("/api/v1/memory/records",["post"]),("/api/v1/memory/records/{record_id}",["get","delete"]),
        ("/api/v1/memory/search",["post"]),("/api/v1/memory/consolidate",["post"]),
        ("/api/v1/memory/export",["get"]),
        ("/api/v1/hypergraph/entities",["post"]),("/api/v1/hypergraph/hyperedges",["post"]),
        ("/api/v1/hypergraph/traverse",["post"]),("/api/v1/hypergraph/causal-path",["post"]),
        ("/api/v1/embeddings/generate",["post"]),
        ("/api/v1/tensors/store",["post"]),("/api/v1/tensors/query",["post"]),
        ("/api/v1/inference/generate",["post"]),("/api/v1/intersection",["post"]),
        ("/api/v1/models",["get"]),("/api/v1/health",["get"]),("/api/v1/metrics",["get"]),
        ("/api/v1/traces/{trace_id}",["get"]),("/api/v1/audit",["get"]),
    ]:
        paths[p] = {m: {"summary": f"{m.upper()} {p}", "responses": {"200": {"description": "OK"}},
                        "security": [{"apiKey": []}]} for m in methods}
    return {"openapi": "3.1.0",
            "info": {"title": "MCA-X API", "version": __version__,
                     "description": "Multidimensional Cognitive Architecture. Auth: X-API-Key header (roles reader/writer/admin, tenant-scoped)."},
            "paths": paths,
            "components": {"securitySchemes": {"apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}}}

def make_server(host="127.0.0.1", port=8765, db_path="mca_x.db", seed=False):
    store = Store(db_path)
    if seed and store.counts()["records"] == 0:
        seed_demo(store)
    elif store.counts()["domains"] == 0:
        store.seed_domains()
    gateway = Gateway(store)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def _handle(self, method):
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = {}
            if raw:
                try: body = json.loads(raw.decode())
                except Exception:
                    return self._send(400, {"error": "invalid JSON body"})
            trace = new_id("req_")
            try:
                status, payload = gateway.handle(method, parsed.path,
                    parse_qs(parsed.query), body, self.headers)
                if isinstance(payload, dict): payload.setdefault("trace_id", trace)
                self._send(status, payload, trace)
            except MCAError as e:
                self._send(e.status, {"error": str(e), "trace_id": trace}, trace)
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}", "trace_id": trace}, trace)
        def _send(self, status, payload, trace=""):
            data = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if trace: self.send_header("X-Trace-Id", trace)
            self.end_headers(); self.wfile.write(data)
        def do_GET(self): self._handle("GET")
        def do_POST(self): self._handle("POST")
        def do_DELETE(self): self._handle("DELETE")
    server = ThreadingHTTPServer((host, port), Handler)
    server.gateway = gateway; server.store = store
    return server

def serve(host="127.0.0.1", port=8765, db_path="mca_x.db", seed=False):
    server = make_server(host, port, db_path, seed)
    print(f"MCA-X listening on http://{host}:{server.server_address[1]} "
          f"(auth_disabled={server.gateway.auth_disabled})")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
