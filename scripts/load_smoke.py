#!/usr/bin/env python3
"""Concurrency/load smoke: parallel clients against a running MCA-X server.

Usage:
  MCA_X_DEV_MODE=1 python3 -m mca_x serve --seed --port 8765 &
  python3 scripts/load_smoke.py --base http://127.0.0.1:8765 \
      --clients 16 --requests-per-client 25 [--api-key KEY]

Reports error rate and p50/p95 latency for reasoning queries. This is a
smoke test, not a capacity benchmark — see docs/DEPLOYMENT.md limits.
"""
import argparse, json, statistics, threading, time, urllib.request, urllib.error


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8765")
    p.add_argument("--clients", type=int, default=16)
    p.add_argument("--requests-per-client", type=int, default=25)
    p.add_argument("--api-key", default="")
    p.add_argument("--query", default="Which dependency vulnerability affects Application A?")
    args = p.parse_args()
    latencies, errors = [], []
    lock = threading.Lock()

    def worker():
        for _ in range(args.requests_per_client):
            body = json.dumps({"query": args.query}).encode()
            req = urllib.request.Request(
                args.base.rstrip("/") + "/api/v1/reasoning/query", data=body,
                headers={"Content-Type": "application/json",
                         **({"X-API-Key": args.api_key} if args.api_key else {})})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    resp.read()
                    status = resp.status
            except urllib.error.HTTPError as e:
                status = e.code
            except Exception as e:
                status = 0
                with lock:
                    errors.append(str(e)[:120])
            with lock:
                latencies.append((time.perf_counter() - t0) * 1000)
                if status not in (200, 0):
                    errors.append(f"HTTP {status}")

    threads = [threading.Thread(target=worker) for _ in range(args.clients)]
    started = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - started
    latencies.sort()
    def pct(q):
        return latencies[min(len(latencies) - 1, int(q * len(latencies)))] if latencies else 0
    total = args.clients * args.requests_per_client
    print(json.dumps({
        "clients": args.clients, "requests": total,
        "errors": len(errors), "error_rate": round(len(errors) / max(1, total), 4),
        "error_samples": errors[:5],
        "p50_ms": round(statistics.median(latencies), 2) if latencies else None,
        "p95_ms": round(pct(0.95), 2),
        "wall_seconds": round(elapsed, 2),
        "requests_per_second": round(total / elapsed, 2) if elapsed else None,
    }, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
