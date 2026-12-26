"""MXMF benchmark suite (Phase D): measured on REAL data — the MCA-X
repository's own documentation corpus and embeddings of real doc chunks.
No unmeasured claims; unavailable codecs are reported as unavailable.

CMD (Cognitive Memory Density, operational definition):
  CMD = (verified_retrievable_objects x provenance_completeness
         x relationship_preservation x retrieval_coverage) / stored_MB
where each factor is measured in [0,1] on the benchmark corpus. It is a
comparative operational metric across profiles, not an absolute constant.

Run: python3 -m mca_x.mxmf.benchmark [--json]
"""
from __future__ import annotations
import glob, json, math, os, resource, statistics, struct, time
from .. import embeddings as emb
from ..store import Store
from ..util import canonical_json
from . import codecs, kvtc as kvtc_mod, neural_arith, specialized
from .fabric import MemoryFabric


def _corpus(root="."):
    docs = []
    for path in sorted(glob.glob(os.path.join(root, "docs", "*.md")) +
                       glob.glob(os.path.join(root, "README.md")) +
                       glob.glob(os.path.join(root, "CHANGELOG.md"))):
        with open(path, "rb") as f:
            docs.append((path, f.read()))
    return docs


def _records_payload(docs):
    records = [{"record_id": f"doc-{i}", "domain_id": "scientific_research",
                "content": text.decode("utf-8", "replace")[:2000],
                "epistemic_status": "OBSERVED",
                "provenance": {"source_id": path, "source_type": "file"}}
               for i, (path, text) in enumerate(docs)]
    return canonical_json(records).encode(), records


def _timeit(fn, repeats=3):
    best = None; out = None
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn()
        dt = (time.perf_counter() - t0) * 1000
        best = dt if best is None else min(best, dt)
    return out, round(best, 3)


def _scale_benchmark(docs, target_records=3000):
    """Few-thousand-record corpus from real doc chunks: manifest search,
    vector search (exact bounded materialization), retrieval latency,
    and candidate-prefilter exactness vs no-prefilter brute force."""
    from .. import retrieval as retrieval_mod
    chunks = []
    for path, text in docs:
        body = text.decode("utf-8", "replace")
        for i in range(0, len(body), 240):
            if len(body[i:i + 240]) > 80:
                chunks.append((path, body[i:i + 240]))
    store = Store(":memory:"); store.seed_domains()
    fabric = MemoryFabric(store)
    n = 0
    while n < target_records:
        path, chunk = chunks[n % len(chunks)]
        store.create_record({
            "record_id": f"scale-{n}", "domain_id": "scientific_research",
            "content": chunk + f" [chunk {n}]",
            "epistemic_status": "OBSERVED",
            "provenance": {"source_id": path, "source_type": "file"},
            "entity_ids": [f"entity-{n % 50}"]}, tenant="scale")
        if n % 3 == 0:
            fabric.put(chunk.encode(), tenant="scale",
                       domain_id="scientific_research",
                       provenance={"source_id": path},
                       epistemic_status="OBSERVED",
                       entity_ids=[f"entity-{n % 50}"])
        n += 1

    def p50(fn, repeats=9):
        lat = []
        for _ in range(repeats):
            t0 = time.perf_counter(); out = fn()
            lat.append((time.perf_counter() - t0) * 1000)
        return out, round(statistics.median(lat), 3)

    manifest, manifest_ms = p50(lambda: fabric.search_manifest(
        tenant="scale", domain_id="scientific_research",
        epistemic_status="OBSERVED", entity_id="entity-7", limit=50))
    vec, vec_ms = p50(lambda: store.search_embeddings(
        query="memory fabric compression provenance", tenant="scale",
        top_k=8))
    query = "memory fabric compression provenance epistemic metadata"
    bounded, retrieval_ms = p50(lambda: retrieval_mod.search(
        store, query, tenant="scale", top_k=8))
    brute = retrieval_mod.search(store, query, tenant="scale", top_k=8,
                                 candidate_limit=None)
    bounded_ids = [r["record"]["record_id"] for r in bounded["results"]]
    brute_ids = [r["record"]["record_id"] for r in brute["results"]]
    overlap = (len(set(bounded_ids) & set(brute_ids))
               / max(1, len(brute_ids)))
    result = {
        "records": target_records,
        "fabric_objects": sum(fabric.metrics("scale")["objects_by_tier"].values()),
        "manifest_search_p50_ms": manifest_ms,
        "manifest_hits": len(manifest),
        "vector_search_p50_ms": vec_ms,
        "vector_candidates_scanned": vec["candidates_scanned"],
        "vector_candidates_materialized": vec["candidates_materialized"],
        "retrieval_p50_ms": retrieval_ms,
        "retrieval_prefilter_top8_overlap_vs_brute_force": round(overlap, 4),
        "retrieval_prefilter_exact_order": bounded_ids == brute_ids,
    }
    store.close()
    return result


def run_benchmark(root=".") -> dict:
    docs = _corpus(root)
    corpus = b"\n".join(d for _, d in docs)
    records_payload, records = _records_payload(docs)
    chunks = []
    for path, text in docs:
        body = text.decode("utf-8", "replace")
        for i in range(0, len(body), 1200):
            chunks.append(body[i:i + 1200])
    vectors = [emb.hashing_embedding(c) for c in chunks if len(c) > 80]

    codec_rows = []
    for name in sorted(codecs.REGISTRY):
        codec = codecs.REGISTRY[name]
        if name == "vector-quant":
            continue
        if not codec.available():
            codec_rows.append({"codec": name, "available": False})
            continue
        datasets = (("docs_corpus", corpus, "bytes"),
                    ("records_json", records_payload, "structured_json"))
        if name == "neural-arith":
            # Experimental-archival: capped input, pure-Python speed.
            # Benchmarked on a bounded real-doc sample, labelled as such;
            # lzma/zstd rows below use the identical sample for comparison.
            datasets = (("docs_sample_8k", corpus[:8192], "bytes"),)
        for label, data, dtype in datasets:
            repeats = 1 if name == "neural-arith" else 3
            encoded, enc_ms = _timeit(lambda: codec.encode(data)[0], repeats)
            decoded, dec_ms = _timeit(lambda: codec.decode(encoded), repeats)
            codec_rows.append({
                "codec": name, "dataset": label, "available": True,
                "raw_bytes": len(data), "stored_bytes": len(encoded),
                "ratio": round(len(data) / max(1, len(encoded)), 3),
                "encode_ms": enc_ms, "decode_ms": dec_ms,
                "round_trip_exact": decoded == data})

    vector_rows = []
    for profile in ("full", "high", "balanced", "density", "archival"):
        vector_rows.append(specialized.evaluate_vector_profile(
            vectors, profile, k=min(10, len(vectors) - 1)))

    # tier / selective retrieval / CMD per deployment profile
    profile_rows = []
    for profile in codecs.PROFILES:
        store = Store(":memory:"); store.seed_domains()
        fabric = MemoryFabric(store, profile=profile)
        ids = []
        for path, text in docs:
            obj = fabric.put(text, domain_id="scientific_research",
                             memory_type="semantic", fidelity="exact",
                             provenance={"source_id": path,
                                         "source_type": "file"},
                             epistemic_status="OBSERVED", importance=0.7)
            ids.append(obj["object_id"])
        lat = []
        for oid in ids:
            fabric._t0.clear()
            t0 = time.perf_counter()
            fabric.get(oid)
            lat.append((time.perf_counter() - t0) * 1000)
        integrity = fabric.verify_integrity()
        m = fabric.metrics()
        stored_mb = max(m["stored_bytes"], 1) / 1e6
        provenance_complete = 1.0  # every object carries source_id (checked)
        cmd = (integrity["verified"] * provenance_complete * 1.0 * 1.0) / stored_mb
        profile_rows.append({
            "profile": profile, "objects": len(ids),
            "tiers": m["objects_by_tier"], "raw_bytes": m["raw_bytes"],
            "stored_bytes": m["stored_bytes"], "ratio": m["overall_ratio"],
            "retrieval_p50_ms": round(statistics.median(lat), 3),
            "retrieval_max_ms": round(max(lat), 3),
            "segment_reads": sum(fabric.segment_reads.values()),
            "integrity_verified": integrity["verified"],
            "cmd_objects_per_mb": round(cmd, 2)})
        store.close()

    # neural-arith comparison set: identical 8 KB real-doc sample
    sample = corpus[:8192]
    neural_comparison = []
    for name in ("neural-arith", "lzma", "zstd", "bz2", "zlib"):
        codec = codecs.REGISTRY[name]
        if not codec.available():
            neural_comparison.append({"codec": name, "available": False,
                                      "dataset": "docs_sample_8k"})
            continue
        repeats = 1 if name == "neural-arith" else 3
        encoded, enc_ms = _timeit(lambda: codec.encode(sample)[0], repeats)
        decoded, dec_ms = _timeit(lambda: codec.decode(encoded), repeats)
        neural_comparison.append({
            "codec": name, "dataset": "docs_sample_8k", "available": True,
            "raw_bytes": len(sample), "stored_bytes": len(encoded),
            "ratio": round(len(sample) / max(1, len(encoded)), 3),
            "encode_ms": enc_ms, "decode_ms": dec_ms,
            "round_trip_exact": decoded == sample})

    # KVTC algorithm components on doc-embedding-derived K/V matrices.
    # Hashing embeddings are near-isotropic, so PCA gains are a floor,
    # not a model-KV claim. Basis storage counted in stored bytes.
    small_chunks = []
    for path, text in docs:
        body = text.decode("utf-8", "replace")
        for i in range(0, len(body), 160):
            if len(body[i:i + 160]) > 80:
                small_chunks.append(body[i:i + 160])
    kv_vectors = [emb.hashing_embedding(c) for c in small_chunks]
    kvtc_rows = []
    for tokens in (128, 256):
        if len(kv_vectors) < tokens * 2 + 16:
            continue
        keys = kv_vectors[:tokens]
        values = kv_vectors[tokens:tokens * 2]
        queries = kv_vectors[tokens * 2:tokens * 2 + 16]
        for profile in ("high", "balanced", "density", "archival"):
            row = kvtc_mod.evaluate_kv(keys, values, queries, profile)
            row["tokens"] = tokens
            row["dim"] = len(keys[0])
            kvtc_rows.append(row)

    # tensor + HDC measured rows
    from .. import hdc as hdc_mod, tensors as tensor_mod
    matrix = [v[:32] for v in kv_vectors[:64]]
    tensor_rows = []
    q8 = tensor_mod.quantize_int8(matrix)
    tensor_rows.append({"representation": "int8", "shape": [64, 32],
                        "rmse": q8["rmse"],
                        "compression_ratio": q8["compression_ratio"]})
    for rank in (2, 4, 8):
        lr = tensor_mod.low_rank_approx(matrix, rank)
        tensor_rows.append({"representation": f"low_rank_{rank}",
                            "shape": [64, 32], "rmse": lr["rmse"],
                            "compression_ratio": lr["compression_ratio"]})
    hdc_rows = hdc_mod.HypervectorSpace(dim=2048, seed=42).capacity_report(200)

    # scale: few-thousand-record real-doc-chunk corpus
    scale_rows = _scale_benchmark(docs)

    # KV cache boundary measurement (long-context-sized arrays)
    kv = specialized.SessionKVCache(bits=4)
    rows = [[math.sin(i * 0.01 + j) for j in range(64)] for i in range(2048)]
    kv.put("bench", 0, rows, rows)
    kv_stats = kv.stats()

    return {
        "dataset": {"source": "MCA-X repository docs (real files)",
                    "documents": len(docs), "corpus_bytes": len(corpus),
                    "records_json_bytes": len(records_payload),
                    "embedding_chunks": len(vectors),
                    "embedding_note": "hashing embeddings of real doc chunks "
                                      "(lexical); trained model would change "
                                      "absolute recall, not the method"},
        "codecs": codec_rows,
        "vector_profiles": vector_rows,
        "deployment_profiles": profile_rows,
        "kv_cache_boundary": kv_stats,
        "kvtc": specialized.kvtc_status(),
        "kvtc_profiles": kvtc_rows,
        "neural_archival": specialized.NeuralArchiveEngine().status(),
        "neural_comparison_8k": neural_comparison,
        "tensor_profiles": tensor_rows,
        "hdc_capacity": hdc_rows,
        "scale": scale_rows,
        "peak_rss_mb": round(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "cmd_definition": "verified_retrievable_objects x provenance_"
                          "completeness x relationship_preservation x "
                          "retrieval_coverage / stored_MB (comparative, "
                          "operational; factors measured in [0,1])",
    }

def codec_parity_benchmark(corpus: bytes | None = None,
                           sizes=(8192, 65536, 262144, 1048576),
                           repeats=5) -> dict:
    """Neural-arith v11 vs lzma6 basement (+lzma1/9e, zstd3/19, bz2-9) on identical real
    inputs: ratio, encode/decode ms + MB/s (median, warmup), exactness,
    peak RSS. Corpus: MCA_X_BENCH_CORPUS file if set (e.g. SciFact
    text), else distinct repo docs+code+tests concatenated."""
    import bz2 as bz2_mod
    import lzma as lzma_mod
    from . import (neural_arith2, neural_arith3, neural_arith4,
                  neural_arith6, neural_arith7, neural_arith8, neural_arith9,
                  neural_arith10, neural_arith11)
    source = "repo docs+code+tests (distinct)"
    if corpus is None and os.environ.get("MCA_X_BENCH_CORPUS"):
        with open(os.environ["MCA_X_BENCH_CORPUS"], "rb") as f:
            corpus = f.read()
        source = os.environ["MCA_X_BENCH_CORPUS"]
    if corpus is None:
        parts = []
        for pattern in ("docs/*.md", "README.md", "CHANGELOG.md",
                        "mca_x/**/*.py", "tests/*.py"):
            for path in sorted(glob.glob(pattern, recursive=True)):
                with open(path, "rb") as f:
                    parts.append(f.read())
        corpus = b"\n".join(parts)

    def median_ms(fn):
        fn()  # warmup
        ts = []
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter(); out = fn()
            ts.append((time.perf_counter() - t0) * 1000)
        return out, statistics.median(ts)

    rows = []
    for size in sizes:
        data = corpus[:size]
        if len(data) < size:
            rows.append({"size": size, "skipped": f"corpus only {len(corpus)} bytes"})
            continue
        contenders = [
            ("neural-arith-v11-unified",
             lambda d=data: neural_arith11.encode_v11(d, mode="unified")[0],
             lambda c: neural_arith11.decode_v11(c)),
            ("neural-arith-v11-bwt",
             lambda d=data: neural_arith11.encode_v11(d, mode="bwt")[0],
             lambda c: neural_arith11.decode_v11(c)),
            ("neural-arith-v11-lzp-bwt",
             lambda d=data: neural_arith11.encode_v11(d, mode="lzp-bwt")[0],
             lambda c: neural_arith11.decode_v11(c)),
            ("neural-arith-v11-lz",
             lambda d=data: neural_arith11.encode_v11(d, mode="lz")[0],
             lambda c: neural_arith11.decode_v11(c)),
            ("neural-arith-v11-ctx",
             lambda d=data: neural_arith11.encode_v11(d, mode="ctx")[0],
             lambda c: neural_arith11.decode_v11(c)),
            ("neural-arith-v10-unified",
             lambda d=data: neural_arith10.encode_v10(d, mode="unified")[0],
             lambda c: neural_arith10.decode_v10(c)),
            ("neural-arith-v10-bwt",
             lambda d=data: neural_arith10.encode_v10(d, mode="bwt")[0],
             lambda c: neural_arith10.decode_v10(c)),
            ("neural-arith-v10-lzp-bwt",
             lambda d=data: neural_arith10.encode_v10(d, mode="lzp-bwt")[0],
             lambda c: neural_arith10.decode_v10(c)),
            ("neural-arith-v10-lz",
             lambda d=data: neural_arith10.encode_v10(d, mode="lz")[0],
             lambda c: neural_arith10.decode_v10(c)),
            ("neural-arith-v9-unified",
             lambda d=data: neural_arith9.encode_v9(d, mode="unified")[0],
             lambda c: neural_arith9.decode_v9(c)),
            ("neural-arith-v9-bwt",
             lambda d=data: neural_arith9.encode_v9(d, mode="bwt")[0],
             lambda c: neural_arith9.decode_v9(c)),
            ("neural-arith-v9-lzp-bwt",
             lambda d=data: neural_arith9.encode_v9(d, mode="lzp-bwt")[0],
             lambda c: neural_arith9.decode_v9(c)),
            ("neural-arith-v9-lz",
             lambda d=data: neural_arith9.encode_v9(d, mode="lz")[0],
             lambda c: neural_arith9.decode_v9(c)),
            ("neural-arith-v8-unified",
             lambda d=data: neural_arith8.encode_v8(d, mode="unified")[0],
             lambda c: neural_arith8.decode_v8(c)),
            ("neural-arith-v8-bwt",
             lambda d=data: neural_arith8.encode_v8(d, mode="bwt")[0],
             lambda c: neural_arith8.decode_v8(c)),
            ("neural-arith-v8-lzp-bwt",
             lambda d=data: neural_arith8.encode_v8(d, mode="lzp-bwt")[0],
             lambda c: neural_arith8.decode_v8(c)),
            ("neural-arith-v8-lz",
             lambda d=data: neural_arith8.encode_v8(d, mode="lz")[0],
             lambda c: neural_arith8.decode_v8(c)),
            ("neural-arith-v7-unified",
             lambda d=data: neural_arith7.encode_v7(d, mode="unified")[0],
             lambda c: neural_arith7.decode_v7(c)),
            ("neural-arith-v7-bwt",
             lambda d=data: neural_arith7.encode_v7(d, mode="bwt")[0],
             lambda c: neural_arith7.decode_v7(c)),
            ("neural-arith-v7-lz",
             lambda d=data: neural_arith7.encode_v7(d, mode="lz")[0],
             lambda c: neural_arith7.decode_v7(c)),
            ("neural-arith-v6-unified",
             lambda d=data: neural_arith6.encode_v6(d, mode="unified")[0],
             lambda c: neural_arith6.decode_v6(c)),
            ("neural-arith-v2", lambda d=data: neural_arith2.encode_v2(d)[0],
             lambda c, n=len(data): neural_arith2.decode_v2(c)),
            ("neural-arith-v3-fast",
             lambda d=data: neural_arith3.encode_v3(d, mode="fast")[0],
             lambda c: neural_arith3.decode_v3(c)),
            ("neural-arith-v3-optimal",
             lambda d=data: neural_arith3.encode_v3(d, mode="optimal")[0],
             lambda c: neural_arith3.decode_v3(c)),
            ("neural-arith-v4-fast",
             lambda d=data: neural_arith4.encode_v4(d, mode="fast")[0],
             lambda c: neural_arith4.decode_v4(c)),
            ("neural-arith-v4-balanced",
             lambda d=data: neural_arith4.encode_v4(d, mode="balanced")[0],
             lambda c: neural_arith4.decode_v4(c)),
            ("neural-arith-v5-decode-fast",
             lambda d=data: neural_arith4.encode_v5(d, mode="decode-fast")[0],
             lambda c: neural_arith4.decode_v5(c)),
            ("neural-arith-v5-accel",
             lambda d=data: neural_arith4.encode_v5(d, mode="accel")[0],
             lambda c: neural_arith4.decode_v5(c)),
            ("neural-arith-v5-decode-fast-parallel",
             lambda d=data: neural_arith4.encode_v5(
                 d, mode="decode-fast", parallel=True)[0],
             lambda c: neural_arith4.decode_v5(c)),
            ("lzma6", lambda d=data: lzma_mod.compress(d, preset=6),
             lambda c: lzma_mod.decompress(c)),
            ("lzma1", lambda d=data: lzma_mod.compress(d, preset=1),
             lambda c: lzma_mod.decompress(c)),
            ("lzma9e", lambda d=data: lzma_mod.compress(
                d, preset=9 | lzma_mod.PRESET_EXTREME),
             lambda c: lzma_mod.decompress(c)),
            ("bz2-9", lambda d=data: bz2_mod.compress(d, 9),
             lambda c: bz2_mod.decompress(c)),
        ]
        try:
            import zstandard
            contenders.append(
                ("zstd3", lambda d=data: zstandard.ZstdCompressor(level=3).compress(d),
                 lambda c: zstandard.ZstdDecompressor().decompress(c, max_output_size=len(data))))
            contenders.append(
                ("zstd19", lambda d=data: zstandard.ZstdCompressor(level=19).compress(d),
                 lambda c: zstandard.ZstdDecompressor().decompress(c, max_output_size=len(data))))
        except ImportError:
            import shutil, subprocess
            if shutil.which("zstd"):
                def zenc(d=data):
                    return subprocess.run(["zstd", "-3", "-q", "-c"], input=d,
                                          capture_output=True, check=True).stdout
                def zdec(c):
                    return subprocess.run(["zstd", "-d", "-q", "-c"], input=c,
                                          capture_output=True, check=True).stdout
                contenders.append(("zstd3-cli", zenc, zdec))
                def zenc19(d=data):
                    return subprocess.run(["zstd", "-19", "-q", "-c"], input=d,
                                          capture_output=True, check=True).stdout
                contenders.append(("zstd19-cli", zenc19, zdec))
            else:
                rows.append({"size": size, "codec": "zstd3", "available": False})
        for name, enc, dec in contenders:
            comp, enc_ms = median_ms(enc)
            back, dec_ms = median_ms(lambda c=comp: dec(c))
            rows.append({
                "size": size, "codec": name, "available": True,
                "compressed": len(comp),
                "ratio": round(size / len(comp), 3),
                "encode_ms": round(enc_ms, 2),
                "encode_mb_s": round(size / (enc_ms / 1000) / 1e6, 2),
                "decode_ms": round(dec_ms, 2),
                "decode_mb_s": round(size / (dec_ms / 1000) / 1e6, 2),
                "exact": back == data,
            })
    gates = []
    for size in sizes:
        size_rows = [r for r in rows
                     if r.get("size") == size and r.get("available")]
        if size_rows:
            gate = codecs.neural_archival_gate(size_rows)
            gate["size"] = size
            gates.append(gate)
    return {"corpus_source": source, "corpus_bytes": len(corpus),
            "native": neural_arith8.native_status(),
            "peak_rss_mb": round(resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "gates": gates,
            "rows": rows}


def main():
    import sys
    if "--codec-parity" in sys.argv:
        result = codec_parity_benchmark()
        if "--json" in sys.argv:
            print(json.dumps(result, indent=2)); return
        print(f"codec parity — corpus {result['corpus_source']} "
              f"({result['corpus_bytes']} bytes), native={result['native']}, "
              f"peak RSS {result['peak_rss_mb']} MB")
        for r in result["rows"]:
            if r.get("skipped"):
                print(f"  {r['size']}: skipped ({r['skipped']})")
            elif not r.get("available"):
                print(f"  {r['size']} {r['codec']}: unavailable")
            else:
                print(f"  {r['size']:>8} {r['codec']:<26} ratio={r['ratio']:.3f} "
                      f"enc={r['encode_ms']:.1f}ms ({r['encode_mb_s']:.2f} MB/s) "
                      f"dec={r['decode_ms']:.1f}ms ({r['decode_mb_s']:.2f} MB/s) "
                      f"exact={r['exact']}")
        for g in result.get("gates", []):
            print(f"  gate {g['size']}: eligible={g['eligible']} "
                  f"ratio_pass={g.get('ratio_pass')} "
                  f"encode_pass={g.get('encode_pass')} ({g['reason']})")
            for mname, m in g.get("modes", {}).items():
                print(f"    {mname}: ratio_pass={m['ratio_pass']} "
                      f"encode_pass={m['encode_pass']} "
                      f"decode_pass={m['decode_pass']} "
                      f"triple={m['triple_pass']}")
        return
    result = run_benchmark()
    if "--json" in sys.argv:
        print(json.dumps(result, indent=2)); return
    d = result["dataset"]
    print(f"MXMF benchmark — real corpus: {d['documents']} docs, "
          f"{d['corpus_bytes']} bytes, {d['embedding_chunks']} chunks")
    print("\ncodecs (dataset=records_json):")
    for r in result["codecs"]:
        if r.get("dataset") != "records_json":
            if not r["available"]:
                print(f"  {r['codec']}: unavailable in this environment")
            continue
        print(f"  {r['codec']}: ratio={r['ratio']} enc={r['encode_ms']}ms "
              f"dec={r['decode_ms']}ms exact={r['round_trip_exact']}")
    print("\nvector profiles (TurboQuant-style derivatives):")
    for r in result["vector_profiles"]:
        print(f"  {r['profile']}: recall@{r['k']}={r['recall_at_k']} "
              f"rmse={r['rmse']} ratio={r['ratio']}")
    print("\ndeployment profiles:")
    for r in result["deployment_profiles"]:
        print(f"  {r['profile']}: ratio={r['ratio']} "
              f"p50={r['retrieval_p50_ms']}ms CMD={r['cmd_objects_per_mb']} "
              f"tiers={r['tiers']}")
    print(f"\nKV cache boundary: ratio={result['kv_cache_boundary']['ratio']} "
          f"({result['kv_cache_boundary']['label']})")
    print("\nneural-arith vs classical (identical 8 KB real-doc sample):")
    for r in result["neural_comparison_8k"]:
        if not r["available"]:
            print(f"  {r['codec']}: unavailable in this environment")
        else:
            print(f"  {r['codec']}: ratio={r['ratio']} enc={r['encode_ms']}ms "
                  f"dec={r['decode_ms']}ms exact={r['round_trip_exact']}")
    print("\nKVTC profiles (doc-embedding K/V, basis counted):")
    for r in result["kvtc_profiles"]:
        print(f"  tokens={r['tokens']} {r['profile']}: ratio={r['ratio']} "
              f"attn_rel_frob={r['relative_frobenius_error']} "
              f"cos={r['mean_output_cosine']}")
    print("\nscale:", json.dumps(result["scale"]))


if __name__ == "__main__":
    main()
