"""CLI: init / seed / serve / query / ingest (files/dirs/URLs/JSON records) /
benchmark / evaluate / backup / restore / export / migrate / create-key."""
from __future__ import annotations
import argparse, json, os, shutil, sys
from . import benchmark as bench, hardware, ingest as ingest_mod, orchestrator
from .store import Store, seed_demo

def main(argv=None):
    p = argparse.ArgumentParser(prog="mca-x", description="MCA-X Multidimensional Cognitive Architecture")
    p.add_argument("--db", default=os.environ.get("MCA_X_DB", "mca_x.db"))
    p.add_argument("--tenant", default="default")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init"); sub.add_parser("seed"); sub.add_parser("hardware")
    sp = sub.add_parser("serve"); sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765); sp.add_argument("--seed", action="store_true")
    qp = sub.add_parser("query"); qp.add_argument("question"); qp.add_argument("--write-memory", action="store_true")
    ip = sub.add_parser("ingest", help="ingest a file, directory, URL, or JSON records file")
    ip.add_argument("target", help="path to file/directory, http(s) URL, or .json records file")
    ip.add_argument("--domain", default="general_knowledge")
    ip.add_argument("--epistemic", default="OBSERVED",
                    choices=["OBSERVED","INFERRED","HYPOTHETICAL","UNKNOWN"])
    ev = sub.add_parser("evaluate", help="real-corpus evaluation vs plain dense-vector RAG")
    ev.add_argument("--corpus", required=True); ev.add_argument("--queries", required=True)
    ev.add_argument("--qrels", required=True); ev.add_argument("--top-k", type=int, default=5)
    ev.add_argument("--limit-queries", type=int, default=0)
    sub.add_parser("migrate", help="apply Postgres migrations (DATABASE_URL)")
    ck = sub.add_parser("create-key", help="generate an API key + MCA_X_API_KEYS entry")
    ck.add_argument("--role", default="admin", choices=["reader","writer","admin"])
    ck.add_argument("--tenant", default="default")
    bp = sub.add_parser("benchmark"); bp.add_argument("--json", action="store_true")
    bk = sub.add_parser("backup"); bk.add_argument("dest")
    rs = sub.add_parser("restore"); rs.add_argument("src")
    ex = sub.add_parser("export"); ex.add_argument("dest")
    args = p.parse_args(argv)

    if args.cmd == "create-key":
        import secrets
        key = secrets.token_urlsafe(32)
        print(f"API key (store it now, it is not saved): {key}")
        print(f"MCA_X_API_KEYS entry: {key}:{args.role}:{args.tenant}")
        return 0
    if args.cmd == "migrate":
        url = os.environ.get("DATABASE_URL", "")
        if not url:
            print("DATABASE_URL is not set", file=sys.stderr); return 2
        from .pgstore import apply_migrations
        print(json.dumps({"applied": apply_migrations(url)}, indent=2)); return 0
    if args.cmd == "evaluate":
        from .evaluate import evaluate
        result = evaluate(args.corpus, args.queries, args.qrels,
                          top_k=args.top_k, limit_queries=args.limit_queries)
        print(json.dumps(result, indent=2)); return 0
    if args.cmd == "hardware":
        print(json.dumps(hardware.detect(), indent=2)); return 0
    if args.cmd == "benchmark":
        result = bench.run_benchmark()
        print(json.dumps(result, indent=2) if args.json else _bench_text(result)); return 0
    if args.cmd == "serve":
        from .server import serve
        serve(args.host, args.port, args.db, seed=args.seed); return 0
    if args.cmd == "restore":
        if not os.path.exists(args.src): print(f"restore source not found: {args.src}", file=sys.stderr); return 1
        shutil.copyfile(args.src, args.db); print(f"restored {args.src} -> {args.db}"); return 0

    if os.environ.get("DATABASE_URL"):
        from .pgstore import PgStore
        store = PgStore(os.environ["DATABASE_URL"])
    else:
        store = Store(args.db)
    try:
        if args.cmd == "init":
            n = store.seed_domains(args.tenant); print(f"initialized {args.db}: {n} domains seeded")
        elif args.cmd == "seed":
            print(json.dumps(seed_demo(store, args.tenant), indent=2))
        elif args.cmd == "query":
            if store.counts(args.tenant)["domains"] == 0: store.seed_domains(args.tenant)
            print(json.dumps(orchestrator.query(store, args.question, tenant=args.tenant,
                         write_memory=args.write_memory), indent=2, default=str))
        elif args.cmd == "ingest":
            if store.counts(args.tenant)["domains"] == 0: store.seed_domains(args.tenant)
            target = args.target
            if target.lower().startswith(("http://", "https://")):
                result = ingest_mod.ingest_url(store, target, args.domain,
                                               args.epistemic, args.tenant, actor="cli")
            elif target.endswith(".json") and os.path.isfile(target):
                # JSON records file (object or list) OR a JSON document:
                # records carry domain_id+content; anything else is a document.
                data = json.load(open(target))
                items = data if isinstance(data, list) else [data]
                if items and all(isinstance(r, dict) and r.get("domain_id") and r.get("content")
                                 for r in items):
                    created = [store.create_record(r, tenant=args.tenant,
                                                   actor="cli")["record_id"] for r in items]
                    result = {"ingested_records": len(created), "record_ids": created}
                else:
                    result = ingest_mod.ingest_path(store, target, args.domain,
                                                    args.epistemic, args.tenant, actor="cli")
            else:
                result = ingest_mod.ingest_path(store, target, args.domain,
                                                args.epistemic, args.tenant, actor="cli")
            print(json.dumps(result, indent=2, default=str))
        elif args.cmd == "backup":
            print(json.dumps(store.backup_to(args.dest), indent=2))
        elif args.cmd == "export":
            with open(args.dest, "w") as f: json.dump(store.export_tenant(args.tenant), f, indent=2)
            print(f"exported tenant {args.tenant} -> {args.dest}")
    finally:
        store.close()
    return 0

def _bench_text(result):
    lines = ["MCA-X benchmark (seeded synthetic dataset, identical queries/budget)"]
    for name, agg in result["systems"].items():
        lines.append(f"{name}: P@5={agg['precision_at_k']} R@5={agg['recall_at_k']} MRR={agg['mrr']} "
                     f"nDCG@5={agg['ndcg_at_k']} coverage={agg['evidence_coverage']} "
                     f"p50={agg['latency_ms']['p50']}ms p95={agg['latency_ms']['p95']}ms")
    lines.append("structural: " + json.dumps(result["structural"]))
    v3 = result.get("v3")
    if v3:
        lines.append(f"benchmark v3 ({v3['dataset']['records']} records, {v3['dataset']['queries']} queries):")
        for name, a in v3["systems"].items():
            lines.append(f"{name}: P@5={a['precision_at_k']} R@5={a['recall_at_k']} MRR={a['mrr']} "
                         f"multi_hop={a['multi_hop_accuracy']} citation_coverage={a['provenance_citation_coverage']} "
                         f"unsupported={a['unsupported_conclusion_rate']} mean_context_tokens={a['mean_context_tokens']} "
                         f"metadata_completeness={a['metadata_completeness']} stale_hit_rate={a['stale_hit_rate']} "
                         f"p50={a['latency_ms']['p50']}ms")
    v2 = result.get("v2")
    if v2:
        lines.append(f"benchmark v2 ({v2['dataset']['records']} records, {v2['dataset']['queries']} queries):")
        for name, a in v2["systems"].items():
            lines.append(f"{name}: P@5={a['precision_at_k']} R@5={a['recall_at_k']} MRR={a['mrr']} "
                         f"nDCG@5={a['ndcg_at_k']} multi_hop={a['multi_hop_accuracy']} "
                         f"citation_coverage={a['provenance_citation_coverage']} "
                         f"unsupported={a['unsupported_conclusion_rate']} "
                         f"mean_context_tokens={a['mean_context_tokens']} p50={a['latency_ms']['p50']}ms")
    return "\n".join(lines)

if __name__ == "__main__":
    raise SystemExit(main())
