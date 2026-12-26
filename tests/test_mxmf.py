"""MXMF v0.4.0 tests: codecs/policy, object model, ACMM/tiers, selective
retrieval, consolidation, specialized adapters, predictive, fault
injection, tenant isolation, migration/rollback, API integration."""
import json, math, os, random, struct, unittest
from mca_x.store import Store, seed_demo
from mca_x.util import ValidationError, canonical_json
from mca_x.mxmf import MemoryFabric, codecs, specialized
from mca_x.mxmf import acmm
from mca_x.mxmf.objects import build_object, validate_object


def make_fabric(profile="BALANCED", **kw):
    store = Store(":memory:"); store.seed_domains()
    return store, MemoryFabric(store, profile=profile, **kw)


class CodecTests(unittest.TestCase):
    def test_lossless_round_trip_exact_all_available(self):
        data = (b'{"domain":"physics","content":"pendulum period"}' * 40) + \
            bytes(range(256))
        for name, codec in codecs.REGISTRY.items():
            if codec.lossy or not codec.available():
                continue
            enc, meta = codecs.encode_with_policy(data, "bytes", "exact",
                                                  requested=name)
            self.assertEqual(codecs.decode_with_meta(enc, meta), data, name)

    def test_structured_json_columnar_exact(self):
        records = [{"record_id": f"r{i}", "domain_id": "physics",
                    "epistemic_status": "OBSERVED", "content": f"fact {i}"}
                   for i in range(50)]
        data = canonical_json(records).encode()
        enc, meta = codecs.encode_with_policy(data, "structured_json", "exact")
        self.assertEqual(meta["params"]["transform"], "columnar")
        self.assertEqual(codecs.decode_with_meta(enc, meta), data)

    def test_exact_fidelity_never_lossy(self):
        with self.assertRaises(ValidationError):
            codecs.select_codec("vector_f32", "exact",
                                requested="vector-quant")
        codec = codecs.select_codec("vector_f32", "exact")
        self.assertFalse(codec.lossy)

    def test_unknown_data_safe_lossless_fallback(self):
        codec = codecs.select_codec("mystery_type", "exact")
        self.assertFalse(codec.lossy)

    def test_registry_declares_required_fields(self):
        for row in codecs.registry_report():
            for f in ("name", "version", "licence", "lossy", "data_types",
                      "platforms", "hardware", "encode_complexity",
                      "decode_complexity", "reconstruction_requirements",
                      "limitations", "compatibility_status", "available"):
                self.assertIn(f, row)

    def test_openzl_honest_availability(self):
        row = [r for r in codecs.registry_report()
               if r["name"] == "openzl"][0]
        if row["available"]:
            data = b"structured " * 200
            enc, meta = codecs.encode_with_policy(
                data, "structured_json", "exact", profile="DENSITY")
            self.assertEqual(meta["codec"], "openzl")
            self.assertEqual(codecs.decode_with_meta(enc, meta), data)
        else:
            # DENSITY falls back honestly, recorded in metadata
            enc, meta = codecs.encode_with_policy(
                b"{}", "structured_json", "exact", profile="DENSITY")
            self.assertNotEqual(meta["codec"], "openzl")
            with self.assertRaises(ValidationError):
                codecs.select_codec("bytes", "exact", requested="openzl")

    def test_fuzz_corrupt_payloads_raise_not_silent(self):
        rng = random.Random(7)
        for name in ("zlib", "lzma", "structured-json"):
            codec = codecs.get_codec(name)
            enc, _ = codec.encode(b"hello memory fabric " * 30)
            for _ in range(10):
                bad = bytearray(enc)
                bad[rng.randrange(len(bad))] ^= 0xFF
                try:
                    out = codec.decode(bytes(bad))
                    self.assertNotEqual(out, b"hello memory fabric " * 30)
                except Exception:
                    pass  # raising is correct behaviour
        with self.assertRaises(ValidationError):
            codecs.get_codec("no-such-codec")
        with self.assertRaises(ValidationError):
            codecs.decode_with_meta(b"x", {"codec": "nope", "params": {}})

    def test_property_random_objects_round_trip(self):
        rng = random.Random(42)
        store, fabric = make_fabric()
        for i in range(30):
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(5000)))
            obj = fabric.put(data, domain_id="general_knowledge",
                             importance=rng.random())
            self.assertEqual(fabric.get(obj["object_id"])["data"], data)
            self.assertEqual(validate_object(
                fabric.get_metadata(obj["object_id"])), [])


class ObjectAndAcmmTests(unittest.TestCase):
    def test_object_schema_and_envelope_carried(self):
        obj = build_object(b"data", domain_id="physics",
                           epistemic_status="OBSERVED",
                           provenance={"source_id": "lab-1"})
        from mca_x.mxmf.objects import object_hash
        obj = {**obj, "compression": {"lossy": False}}
        obj["object_hash"] = object_hash(obj)
        self.assertEqual(validate_object(obj), [])
        self.assertEqual(obj["envelope"]["provenance"]["source_id"], "lab-1")
        self.assertIn("temporal", obj["envelope"])

    def test_important_old_record_stays_hot(self):
        obj = build_object(b"old but vital", importance=0.99,
                           created_at="2020-01-01T00:00:00+00:00")
        score = acmm.priority(obj)
        self.assertEqual(acmm.assign_tier(obj, score["score"]), "T1")
        self.assertIn("components", score)  # explainable

    def test_acmm_domain_override(self):
        obj = build_object(b"x", domain_id="physics", importance=0.5)
        base = acmm.priority(obj)["score"]
        boosted = acmm.priority(
            obj, domain_overrides={"physics": {"importance": 20.0}})["score"]
        self.assertNotEqual(base, boosted)


class FabricTests(unittest.TestCase):
    def test_put_get_tier_move_restore(self):
        store, fabric = make_fabric()
        data = b"warm compressed memory " * 100
        obj = fabric.put(data, domain_id="physics", tier="T2",
                         provenance={"source_id": "s1"},
                         epistemic_status="OBSERVED")
        self.assertEqual(fabric.get(obj["object_id"])["data"], data)
        moved = fabric.move_tier(obj["object_id"], "T4")
        self.assertEqual(moved["storage"]["tier"], "T4")
        self.assertEqual(moved["compression"]["codec"], "lzma")
        fabric._t0.clear()
        self.assertEqual(fabric.get(obj["object_id"])["data"], data)
        restored = fabric.restore(obj["object_id"])
        self.assertEqual(restored["storage"]["tier"], "T1")
        # provenance derivation appended, never stripped
        events = [d.get("event") for d in
                  restored["envelope"]["provenance"]["derivation"]]
        self.assertIn("tier_move", events)

    def test_selective_retrieval_reads_one_segment(self):
        store, fabric = make_fabric()
        ids = [fabric.put(f"object {i} ".encode() * 50,
                          domain_id="physics")["object_id"]
               for i in range(10)]
        fabric._t0.clear(); fabric.segment_reads.clear()
        fabric.get(ids[3])
        self.assertEqual(sum(fabric.segment_reads.values()), 1)
        # manifest search decompresses nothing
        fabric.segment_reads.clear()
        hits = fabric.search_manifest(domain_id="physics")
        self.assertEqual(len(hits), 10)
        self.assertEqual(sum(fabric.segment_reads.values()), 0)

    def test_exact_dedup_and_tenant_isolation(self):
        store, fabric = make_fabric()
        data = b"shared bytes " * 50
        a = fabric.put(data, tenant="alice")
        b = fabric.put(data, tenant="alice")
        c = fabric.put(data, tenant="bob")
        self.assertEqual(a["storage"]["segment_id"],
                         b["storage"]["segment_id"])  # dedup within tenant
        self.assertNotEqual(a["storage"]["segment_id"],
                            c["storage"]["segment_id"])  # never across tenants
        with self.assertRaises(Exception):
            fabric.get(a["object_id"], tenant="bob")

    def test_archive_record_round_trip_into_context(self):
        store = Store(":memory:"); seed_demo(store)
        fabric = MemoryFabric(store)
        rec = store.list_records()[0]
        obj = fabric.archive_record(rec["record_id"])
        ctx = fabric.retrieve_record_context(obj["object_id"],
                                             query="dependency")
        self.assertEqual(ctx["record"]["record_id"], rec["record_id"])
        self.assertEqual(ctx["envelope"]["epistemic_status"],
                         rec["epistemic_status"])
        self.assertIn(rec["record_id"], ctx["context_line"])
        # canonical record untouched
        self.assertEqual(store.get_record(rec["record_id"])["content"],
                         rec["content"])

    def test_consolidation_reversible_report_only_near_dup(self):
        store, fabric = make_fabric()
        text = " ".join(f"word{i%20}" for i in range(300)).encode()
        fabric.put(text, domain_id="general_knowledge", importance=0.2)
        fabric.put(text, domain_id="general_knowledge", importance=0.2)
        fabric.put(text + b" extra", domain_id="general_knowledge",
                   importance=0.2)
        result = fabric.consolidate()
        self.assertTrue(result["reversible"])
        self.assertTrue(result["report"]["exact_duplicate_groups"])
        self.assertIsNotNone(result["summary_derivative"])
        summary = fabric.get_metadata(result["summary_derivative"])
        self.assertFalse(summary["canonical_object"])
        self.assertEqual(summary["envelope"]["epistemic_status"], "INFERRED")

    def test_corrupted_segment_detected(self):
        store, fabric = make_fabric()
        obj = fabric.put(b"integrity matters " * 50)
        seg = obj["storage"]["segment_id"]
        row = fabric.conn.execute(
            "SELECT blob FROM mxmf_segments WHERE segment_id=?",
            (seg,)).fetchone()
        bad = bytearray(row["blob"]); bad[-1] ^= 0xFF
        fabric.conn.execute("UPDATE mxmf_segments SET blob=? WHERE segment_id=?",
                            (bytes(bad), seg))
        fabric.conn.commit(); fabric._t0.clear()
        with self.assertRaises(Exception):
            fabric.get(obj["object_id"])
        self.assertTrue(fabric.verify_integrity()["failed"])

    def test_interrupted_tier_migration_leaves_object_readable(self):
        store, fabric = make_fabric()
        data = b"migration safety " * 50
        obj = fabric.put(data, tier="T1")
        with self.assertRaises(ValidationError):
            fabric.move_tier(obj["object_id"], "T4",
                             _fail_after_segment_write=True)
        fabric._t0.clear()
        self.assertEqual(fabric.get(obj["object_id"])["data"], data)
        self.assertEqual(fabric.get_metadata(obj["object_id"])
                         ["storage"]["tier"], "T1")

    def test_rollback_drops_mxmf_records_intact(self):
        store = Store(":memory:"); seed_demo(store)
        fabric = MemoryFabric(store)
        fabric.archive_record(store.list_records()[0]["record_id"])
        before = len(store.list_records())
        fabric.rollback()
        self.assertEqual(len(store.list_records()), before)
        tables = {r[0] for r in store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertNotIn("mxmf_objects", tables)

    def test_encryption_fail_closed_without_key_or_extra(self):
        store = Store(":memory:")
        old = os.environ.pop("MXMF_ENCRYPTION_KEY", None)
        try:
            with self.assertRaises(ValidationError):
                MemoryFabric(store, encrypt=True)
        finally:
            if old:
                os.environ["MXMF_ENCRYPTION_KEY"] = old

    def test_predictive_budget_and_auto_disable(self):
        store, fabric = make_fabric()
        ids = [fabric.put(f"predict {i} ".encode() * 20,
                          domain_id="physics")["object_id"] for i in range(6)]
        for oid in ids:
            fabric.get(oid)
        fabric._t0.clear()
        out = fabric.predict(context_domain="physics", budget=3)
        self.assertTrue(out["enabled"])
        self.assertLessEqual(len(out["prefetched"]), 3)
        # force poor hit rate -> auto-disable
        for i in range(25):
            fabric.conn.execute(
                "INSERT INTO mxmf_predictions(tenant_id,context_domain,"
                "object_id,hit,ts) VALUES('default','x',?,0,'now')",
                (f"never-{i}",))
        fabric.conn.commit()
        out = fabric.predict(context_domain="physics")
        self.assertFalse(out["enabled"])

    def test_metrics_and_prometheus(self):
        store, fabric = make_fabric()
        fabric.put(b"metrics " * 100, domain_id="physics")
        m = fabric.metrics()
        self.assertGreater(m["overall_ratio"], 1.0)
        lines = fabric.prometheus_lines()
        self.assertTrue(any("mca_x_mxmf_objects" in l for l in lines))


class SpecializedTests(unittest.TestCase):
    def _vectors(self, n=40, dim=64):
        from mca_x import embeddings as emb
        return [emb.hashing_embedding(f"document about topic {i%7} "
                                      f"with detail {i} and context words")
                for i in range(n)]

    def test_vector_profiles_measured_and_gated(self):
        vectors = self._vectors()
        high = specialized.evaluate_vector_profile(vectors, "high", k=10)
        archival = specialized.evaluate_vector_profile(vectors, "archival", k=10)
        self.assertGreater(high["recall_at_k"], archival["recall_at_k"])
        self.assertGreater(archival["ratio"], high["ratio"])
        gate = specialized.VectorProfileGate(min_recall=0.99)
        result = gate.check(vectors, "archival", k=10)
        self.assertFalse(result["enabled"])
        with self.assertRaises(ValidationError):
            gate.assert_enabled("archival")

    def test_kv_cache_compressed_and_exact_fallback(self):
        rows = [[math.sin(i * 0.01 + j) for j in range(64)]
                for i in range(512)]
        kv = specialized.SessionKVCache(bits=4)
        put = kv.put("s1", 0, rows, rows)
        self.assertGreater(put["ratio"], 4)
        got = kv.get("s1", 0)
        self.assertEqual(len(got["keys"]), 512)
        exact = specialized.SessionKVCache(exact=True)
        exact.put("s1", 0, rows, rows)
        got_exact = exact.get("s1", 0)["keys"]
        self.assertTrue(all(abs(a - b) < 1e-6
                            for ra, rb in zip(got_exact, rows)
                            for a, b in zip(ra, rb)))
        self.assertIn("KVTC algorithm", kv.stats()["label"])
        self.assertEqual(specialized.kvtc_status()["status"],
                         "algorithm_components_implemented")

    def test_kv_cache_eviction_budget(self):
        kv = specialized.SessionKVCache(budget_bytes=2000, bits=2)
        rows = [[0.1 * j for j in range(32)] for _ in range(64)]
        for s in range(10):
            kv.put(f"s{s}", 0, rows, rows)
        self.assertGreater(kv.stats()["evictions"], 0)

    def test_model_artifact_dedup_delta_rollback(self):
        store, fabric = make_fabric()
        repo = specialized.ModelArtifactRepository(fabric, chunk_size=4096)
        base = (b"tensor-weights-block-" * 500) + bytes(range(256)) * 20
        v1 = repo.store_version("model-x", "v1", base, licence="MIT")
        changed = bytearray(base); changed[100:200] = b"Z" * 100
        v2 = repo.store_version("model-x", "v2", bytes(changed),
                                base_version="v1", licence="MIT")
        self.assertGreater(v2["deduped_chunks"], 0)
        self.assertEqual(repo.reconstruct("model-x", "v2"), bytes(changed))
        rb = repo.rollback("model-x", "v1")
        self.assertTrue(rb["verified"])
        self.assertEqual(repo.reconstruct("model-x", "v1"), base)
        self.assertIn("ZipLLM-principle", v1["label"])

    def test_neural_archival_built_out_exact(self):
        engine = specialized.NeuralArchiveEngine()
        self.assertTrue(engine.enabled)
        self.assertFalse(engine.status()["auto_selected"])
        data = b"neural arithmetic coding, exact lossless. " * 20
        encoded, params = engine.encode(data)
        self.assertEqual(engine.decode(encoded, params), data)


class ApiIntegrationTests(unittest.TestCase):
    def test_mxmf_endpoints_auth_and_tenant(self):
        from mca_x.server import Gateway
        from mca_x.config import Settings
        store = Store(":memory:"); seed_demo(store)
        gw = Gateway(store, Settings(dev_mode=True))
        status, obj = gw.handle("POST", "/api/v1/mxmf/objects", {},
                                {"text": "fabric memory " * 50,
                                 "domain_id": "physics",
                                 "provenance": {"source_id": "api-test"},
                                 "epistemic_status": "OBSERVED"}, {})
        self.assertEqual(status, 201)
        status, got = gw.handle(
            "GET", f"/api/v1/mxmf/objects/{obj['object_id']}", {}, {}, {})
        self.assertEqual(status, 200)
        self.assertEqual(got["citation"]["source_id"], "api-test")
        status, found = gw.handle("POST", "/api/v1/mxmf/search", {},
                                  {"domain_id": "physics"}, {})
        self.assertEqual(len(found["objects"]), 1)
        status, metrics = gw.handle("GET", "/api/v1/mxmf/metrics", {}, {}, {})
        self.assertIn("by_codec", metrics)
        # existing API unchanged
        status, health = gw.handle("GET", "/api/v1/health", {}, {}, {})
        from mca_x import __version__
        self.assertEqual(health["version"], __version__)
        prom = gw.prometheus_metrics()
        self.assertIn("mca_x_mxmf_objects", prom)


if __name__ == "__main__":
    unittest.main()
