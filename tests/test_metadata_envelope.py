"""v0.3.0 tests: metadata-carrying vectors end-to-end."""
import json, os, sqlite3, tempfile, unittest
from mca_x import embeddings as emb, envelope as env_mod, hdc, retrieval
from mca_x.benchmark import run_benchmark_v3
from mca_x.store import Store, seed_demo
from mca_x.util import canonical_json


def fresh(seed=True):
    s = Store(":memory:")
    if seed:
        seed_demo(s)
    else:
        s.seed_domains()
    return s


def make_record(s, rid="r1", status="OBSERVED", **kw):
    rec = {"record_id": rid, "domain_id": "general_knowledge",
           "content": "Zephyr system rating is 42 units under verified protocol.",
           "epistemic_status": status,
           "provenance": {"source_id": "src-1", "source_type": "report",
                          "source_uri": "https://example.org/report",
                          "author": "A. Operator"},
           "valid_from": "2025-01-01", "entity_ids": []}
    rec.update(kw)
    return s.create_record(rec)


class TestEnvelopeSchema(unittest.TestCase):
    def test_envelope_complete_and_integrity(self):
        s = fresh(False); rec = make_record(s)
        env = rec["metadata_envelope"]
        self.assertEqual(env_mod.verify_envelope(env), [])
        self.assertTrue(env_mod.is_complete(env))
        for f in env_mod.ENVELOPE_FIELDS:
            self.assertIn(f, env)
        self.assertEqual(env["epistemic_status"], "OBSERVED")
        self.assertEqual(env["temporal"]["valid_from"], "2025-01-01")
        self.assertEqual(env["provenance"]["source_uri"], "https://example.org/report")
        self.assertEqual(env["embedding_space"]["space_id"], "euclidean-hash-v1")
        tampered = dict(env); tampered["epistemic_status"] = "VERIFIED"
        self.assertTrue(env_mod.verify_envelope(tampered))

    def test_both_spaces_carry_envelopes(self):
        s = fresh(False); make_record(s)
        for space in ("euclidean-hash-v1", "poincare-hash-v1"):
            rows = s.embedding_rows("default", space)
            self.assertEqual(len(rows), 1)
            self.assertTrue(env_mod.is_complete(rows[0]["metadata_envelope"]))
            self.assertEqual(rows[0]["metadata_envelope"]["embedding_space"]["geometry"],
                             "euclidean" if "euclidean" in space else "poincare")

    def test_migration_backfill_idempotent(self):
        # Simulate a v0.2 database: records with bare embedding blob, no
        # embeddings table, no superseded_by/metadata columns.
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "old.db")
            conn = sqlite3.connect(path)
            conn.executescript("""
            CREATE TABLE domains(domain_id TEXT, version TEXT, tenant_id TEXT,
              definition TEXT, created_at TEXT, PRIMARY KEY(domain_id,version,tenant_id));
            CREATE TABLE records(record_id TEXT PRIMARY KEY, tenant_id TEXT,
              domain_id TEXT, record_type TEXT, content TEXT, entity_ids TEXT,
              dimensions TEXT, attributes TEXT, epistemic_status TEXT,
              confidence REAL, provenance TEXT, relationships TEXT,
              schema_version TEXT, acl TEXT, layer INTEGER, importance REAL,
              valid_from TEXT, valid_until TEXT, archived INTEGER DEFAULT 0,
              version INTEGER DEFAULT 1, created_at TEXT, updated_at TEXT,
              embedding TEXT);
            CREATE TABLE record_versions(record_id TEXT, version INTEGER,
              snapshot TEXT, changed_at TEXT, PRIMARY KEY(record_id,version));
            CREATE TABLE entities(entity_id TEXT PRIMARY KEY, tenant_id TEXT,
              domain_id TEXT, name TEXT, entity_type TEXT, attributes TEXT,
              created_at TEXT, updated_at TEXT, version INTEGER DEFAULT 1);
            CREATE TABLE hyperedges(hyperedge_id TEXT PRIMARY KEY, tenant_id TEXT,
              domain_id TEXT, relation_type TEXT, directed INTEGER, causal INTEGER,
              epistemic_status TEXT, evidence TEXT, provenance TEXT,
              valid_from TEXT, valid_until TEXT, version INTEGER DEFAULT 1,
              created_at TEXT);
            CREATE TABLE hyperedge_members(hyperedge_id TEXT, entity_id TEXT,
              role TEXT, position INTEGER, PRIMARY KEY(hyperedge_id,entity_id,role));
            CREATE TABLE tensors(tensor_id TEXT PRIMARY KEY, tenant_id TEXT,
              domain_id TEXT, name TEXT, shape TEXT, representation TEXT, data TEXT,
              coordinates TEXT, compression TEXT, provenance TEXT, integrity TEXT,
              version INTEGER DEFAULT 1, created_at TEXT);
            CREATE TABLE audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT,
              tenant_id TEXT, actor TEXT, action TEXT, detail TEXT, trace_id TEXT);
            CREATE TABLE routing_examples(id INTEGER PRIMARY KEY AUTOINCREMENT,
              tenant_id TEXT, query TEXT, domain_id TEXT, created_at TEXT);
            CREATE TABLE retrieval_traces(trace_id TEXT PRIMARY KEY, tenant_id TEXT,
              query TEXT, trace TEXT, created_at TEXT);
            """)
            legacy = emb.embed("Legacy fact about zephyrs.", "euclidean-hash-v1")
            conn.execute("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         ("legacy-1", "default", "general_knowledge", "fact",
                          "Legacy fact about zephyrs.", "[]", "{}", "{}",
                          "OBSERVED", None, '{"source_id":"old-src"}', "[]", "1.0",
                          "{}", 3, 0.5, "2024-01-01", None, 0, 1,
                          "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00",
                          canonical_json(legacy)))
            conn.commit(); conn.close()
            s = Store(path)  # migration + backfill on open
            rows = s.embedding_rows("default", "euclidean-hash-v1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["vector"], legacy["vector"])  # preserved exactly
            env = rows[0]["metadata_envelope"]
            self.assertTrue(env_mod.is_complete(env))
            self.assertEqual(env["provenance"]["source_id"], "old-src")
            self.assertEqual(env["provenance"]["derivation"][-1]["event"], "envelope_backfill")
            self.assertEqual(len(s.embedding_rows("default", "poincare-hash-v1")), 1)
            again = s.backfill_embeddings()
            self.assertEqual(again["backfilled_embedding_rows"], 0)  # idempotent
            s.close()


class TestLifecycleSync(unittest.TestCase):
    def test_update_epistemic_archive_delete_sync(self):
        s = fresh(False); make_record(s)
        s.set_epistemic_status("r1", "VERIFIED")
        env = s.get_envelope("r1")
        self.assertEqual(env["epistemic_status"], "VERIFIED")
        self.assertEqual(env["record_version"], 2)
        self.assertTrue(any(d["event"] == "record_update"
                            for d in env["provenance"]["derivation"]))
        s.mark_contradicted("r1")
        self.assertEqual(s.get_envelope("r1")["epistemic_status"], "CONTRADICTED")
        hits = s.search_embeddings(query="zephyr rating")["hits"]
        self.assertEqual(hits, [])  # contradicted excluded by carried metadata
        hits = s.search_embeddings(query="zephyr rating", include_contradicted=True)["hits"]
        self.assertEqual(len(hits), 1)
        s.archive_record("r1")
        self.assertEqual(s.search_embeddings(query="zephyr rating",
                                             include_contradicted=True)["hits"], [])
        self.assertEqual(len(s.search_embeddings(
            query="zephyr rating", include_contradicted=True,
            include_archived=True)["hits"]), 1)
        s.delete_record("r1")
        self.assertEqual(s.embedding_rows("default", include_archived=True), [])

    def test_supersede_syncs_both_envelopes(self):
        s = fresh(False); make_record(s)
        out = s.supersede_record("r1", {
            "record_id": "r2", "domain_id": "general_knowledge",
            "content": "Zephyr system rating is 43 units under verified protocol.",
            "epistemic_status": "OBSERVED",
            "provenance": {"source_id": "src-2", "source_type": "report"}})
        old_env = s.get_envelope("r1")
        self.assertEqual(old_env["temporal"]["superseded_by"], "r2")
        self.assertTrue(old_env["archived"])
        self.assertTrue(any(d["event"] == "superseded"
                            for d in old_env["provenance"]["derivation"]))
        self.assertEqual(out["new_record"]["metadata_envelope"]["provenance"]["source_id"],
                         "src-2")

    def test_stale_vector_excluded_and_repaired(self):
        s = fresh(False); make_record(s)
        # Simulate divergence: record content changed behind the envelope.
        s.conn.execute("UPDATE records SET content='tampered content', version=99 "
                       "WHERE record_id='r1'")
        s.conn.commit()
        report = s.verify_embeddings()
        self.assertEqual(len(report["stale"]), 2)  # both spaces flagged
        self.assertEqual(s.search_embeddings(query="zephyr rating")["hits"], [])
        repaired = s.repair_stale_embeddings()
        self.assertIn("r1", repaired["repaired"])
        env = s.get_envelope("r1")
        self.assertEqual(env["record_version"], 99)
        self.assertTrue(any(d["event"] == "stale_vector_reembedded"
                            for d in env["provenance"]["derivation"]))

    def test_tampered_envelope_never_served(self):
        s = fresh(False); make_record(s)
        row = s.conn.execute("SELECT metadata FROM embeddings WHERE record_id='r1' "
                             "AND space_id='euclidean-hash-v1'").fetchone()
        env = json.loads(row["metadata"]); env["epistemic_status"] = "VERIFIED"
        s.conn.execute("UPDATE embeddings SET metadata=? WHERE record_id='r1' "
                       "AND space_id='euclidean-hash-v1'", (canonical_json(env),))
        s.conn.commit(); s._invalidate(); s._verified_envelopes.clear()
        result = s.search_embeddings(query="zephyr rating")
        self.assertEqual(result["hits"], [])
        self.assertEqual(result["stale_excluded"], 1)

    def test_consolidation_appends_derivation(self):
        s = fresh(False)
        make_record(s, importance=0.01, created_at="2020-01-01T00:00:00+00:00")
        out = s.consolidate()
        self.assertIn("r1", out["archived"])
        env = s.get_envelope("r1")
        self.assertTrue(env["archived"])
        self.assertEqual(env["memory_layer"], 5)
        self.assertTrue(any(d["event"] == "consolidation_archive"
                            for d in env["provenance"]["derivation"]))
        self.assertEqual(env["provenance"]["source_id"], "src-1")  # never stripped


class TestMetadataVectorSearch(unittest.TestCase):
    def test_filters_on_carried_metadata(self):
        s = fresh(False)
        make_record(s, "a", content="Alpha zephyr rating report one.")
        make_record(s, "b", content="Alpha zephyr rating report two.",
                    provenance={"source_id": "other-src", "source_type": "report"},
                    valid_from="2025-01-01", valid_until="2025-12-31")
        make_record(s, "c", status="HYPOTHETICAL",
                    content="Alpha zephyr rating conjecture three.")
        hits = s.search_embeddings(query="alpha zephyr rating", top_k=10)["hits"]
        self.assertEqual({h["record_id"] for h in hits}, {"a", "b", "c"})
        for h in hits:
            self.assertTrue(env_mod.is_complete(h["metadata_envelope"]))
            self.assertEqual(h["citation"]["source_id"],
                             h["metadata_envelope"]["provenance"]["source_id"])
        hits = s.search_embeddings(query="alpha zephyr", source_id="other-src")["hits"]
        self.assertEqual([h["record_id"] for h in hits], ["b"])
        hits = s.search_embeddings(query="alpha zephyr", as_of="2026-06-01")["hits"]
        self.assertNotIn("b", {h["record_id"] for h in hits})  # expired at as_of
        hits = s.search_embeddings(query="alpha zephyr",
                                   epistemic_statuses=["OBSERVED"])["hits"]
        self.assertNotIn("c", {h["record_id"] for h in hits})
        hits = retrieval.vector_search(s, query="alpha zephyr",
                                       domain_ids=["physics"])["hits"]
        self.assertEqual(hits, [])

    def test_envelope_drives_exclusion_not_record_row(self):
        # No join-back dependence: make the RECORD row look fine while the
        # carried envelope says CONTRADICTED/expired — search must obey the
        # envelope. (Content/version unchanged, so integrity still holds.)
        s = fresh(False)
        make_record(s, "x", status="CONTRADICTED",
                    content="Beta zephyr rating disputed claim.")
        s.conn.execute("UPDATE records SET epistemic_status='VERIFIED' WHERE record_id='x'")
        s.conn.commit(); s._invalidate()
        self.assertEqual(s.search_embeddings(query="beta zephyr rating")["hits"], [])

    def test_poincare_space_search(self):
        s = fresh()
        result = s.search_embeddings(query="dependency vulnerability",
                                     space_id="poincare-hash-v1", top_k=3)
        self.assertTrue(result["hits"])
        self.assertEqual(result["hits"][0]["metadata_envelope"]
                         ["embedding_space"]["geometry"], "poincare")


class TestOtherRepresentations(unittest.TestCase):
    def test_tensor_envelope_preserved(self):
        s = fresh(False)
        t = s.store_tensor({"name": "m", "data": [[1.0, 2.0], [3.0, 4.0]],
                            "representation": "int8", "domain_id": "physics",
                            "epistemic_status": "OBSERVED",
                            "provenance": {"source_id": "lab-1", "source_type": "measurement"},
                            "valid_from": "2025-01-01"})
        env = t["metadata_envelope"]
        self.assertTrue(env_mod.is_complete(env))
        self.assertEqual(env["kind"], "tensor")
        self.assertTrue(any(d["event"] == "tensor_compression"
                            for d in env["provenance"]["derivation"]))
        sliced = s.query_tensor(t["tensor_id"], slices=[0, None])
        self.assertEqual(sliced["metadata_envelope"], env)  # intact
        lr = s.store_tensor({"name": "lr", "data": [[1.0, 0.0], [0.0, 1.0]],
                             "representation": "low_rank", "rank": 1,
                             "provenance": {"source_id": "lab-2"}})
        self.assertTrue(env_mod.is_complete(
            s.query_tensor(lr["tensor_id"])["metadata_envelope"]))

    def test_hdc_binding_envelope_preserved(self):
        s = fresh(False); rec = make_record(s)
        space = hdc.HypervectorSpace(dim=512)
        binding = hdc.encode_record_with_envelope(
            space, {"subject": "zephyr", "rating": "42"}, rec["metadata_envelope"])
        self.assertTrue(env_mod.is_complete(binding["metadata_envelope"]))
        self.assertEqual(binding["metadata_envelope"]["provenance"]["source_id"], "src-1")
        out = hdc.cleanup_with_envelope(space, binding, ["42", "99", "7"])
        self.assertEqual(out["metadata_envelope"], binding["metadata_envelope"])
        unbound = hdc.unbind_filler_with_envelope(space, binding, "rating",
                                                  ["42", "99", "7"])
        self.assertEqual(unbound["results"][0]["symbol"], "42")
        self.assertEqual(unbound["metadata_hash"], binding["metadata_hash"])

    def test_hypergraph_envelopes(self):
        s = fresh()
        ent = s.get_entity("dep_x")
        self.assertTrue(env_mod.is_complete(ent["metadata_envelope"]))
        edge = s.list_hyperedges()[0]
        self.assertTrue(env_mod.is_complete(edge["metadata_envelope"]))
        self.assertEqual(edge["metadata_envelope"]["epistemic_status"],
                         edge["epistemic_status"])


class TestAdapterAndRoundTrip(unittest.TestCase):
    def test_adapter_stub_envelope_identical_schema(self):
        s = fresh(False); rec = make_record(s)
        def stub(url, payload, headers):
            self.assertTrue(url.endswith("/embeddings"))
            return {"data": [{"index": i, "embedding": [0.1 * (i + 1)] * 8}
                             for i in range(len(payload["input"]))]}
        adapter = emb.OpenAICompatibleEmbeddingAdapter(
            model="test-embed-1", base_url="http://localhost:11434/v1",
            api_key="test", transport=stub)
        item = adapter.embed_one(rec["content"], rec)
        env = item["metadata_envelope"]
        self.assertEqual(env_mod.verify_envelope(env), [])
        self.assertEqual(env["embedding_space"]["model"], "test-embed-1")
        self.assertEqual(env["embedding_space"]["dim"], 8)
        # swapping hashing -> trained changes only space metadata (+hash)
        hash_env = rec["metadata_envelope"]
        for key in env:
            if key not in ("embedding_space", "metadata_hash"):
                self.assertEqual(env[key], hash_env[key], key)
        with self.assertRaises(Exception):
            emb.OpenAICompatibleEmbeddingAdapter(model="gemma-embed")

    def test_adapter_batch_retry_dim_validation(self):
        calls = {"n": 0}
        def flaky(url, payload, headers):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("transient")
            return {"data": [{"index": i, "embedding": [1.0, 0.0]}
                             for i in range(len(payload["input"]))]}
        adapter = emb.OpenAICompatibleEmbeddingAdapter(
            model="m", base_url="http://x/v1", transport=flaky,
            batch_size=2, sleep=lambda _s: None)
        items = adapter.embed_texts(["a", "b", "c"])
        self.assertEqual(len(items), 3)
        bad = emb.OpenAICompatibleEmbeddingAdapter(
            model="m", base_url="http://x/v1", transport=flaky, expected_dim=99)
        with self.assertRaises(Exception):
            bad.embed_texts(["a"])

    def test_export_import_envelope_byte_for_byte(self):
        s = fresh(); make_record(s, "keep")
        exported = s.export_tenant()
        before = {e["record_id"] + e["space"]["space_id"]:
                  canonical_json(e["metadata_envelope"])
                  for e in exported["embeddings"]}
        s2 = Store(":memory:")
        s2.import_tenant(exported)
        after = {e["record_id"] + e["space"]["space_id"]:
                 canonical_json(e["metadata_envelope"])
                 for e in s2.export_tenant()["embeddings"]}
        self.assertEqual(before, after)

    def test_backup_preserves_envelopes(self):
        s = fresh()
        with tempfile.TemporaryDirectory() as td:
            dest = os.path.join(td, "backup.db")
            s.backup_to(dest)
            s2 = Store(dest)
            self.assertEqual(canonical_json(s.get_envelope(
                s.list_records()[0]["record_id"])),
                canonical_json(s2.get_envelope(s2.list_records()[0]["record_id"])))
            s2.close()


class TestBenchmarkV3(unittest.TestCase):
    def test_metadata_vectors_beat_plain_dense(self):
        result = run_benchmark_v3()
        plain = result["systems"]["plain_dense_vector_rag"]
        mca = result["systems"]["mca_x_metadata_vectors"]
        self.assertEqual(mca["metadata_completeness"], 1.0)
        self.assertEqual(plain["metadata_completeness"], 0.0)
        self.assertLess(mca["stale_hit_rate"], plain["stale_hit_rate"])
        # five v2 metrics not regressed vs the dense comparator
        self.assertGreater(mca["precision_at_k"], plain["precision_at_k"])
        self.assertGreater(mca["provenance_citation_coverage"],
                           plain["provenance_citation_coverage"])
        self.assertLess(mca["unsupported_conclusion_rate"],
                        plain["unsupported_conclusion_rate"])
        self.assertGreater(mca["multi_hop_accuracy"], plain["multi_hop_accuracy"])
        self.assertLess(mca["mean_context_tokens"], plain["mean_context_tokens"])
        self.assertGreaterEqual(mca["recall_at_k"], plain["recall_at_k"])


if __name__ == "__main__":
    unittest.main()
