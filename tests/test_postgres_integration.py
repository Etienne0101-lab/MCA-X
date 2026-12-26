"""Postgres+pgvector integration tests.

Gated on DATABASE_URL: skipped cleanly locally (no Postgres in the dev
VM), run in CI against a pgvector service (ci/mca-x-ci.yml postgres job).
Uses a unique tenant so it can run against a shared database.
"""
import os, unittest, uuid

DATABASE_URL = os.environ.get("DATABASE_URL", "")


@unittest.skipUnless(DATABASE_URL, "DATABASE_URL not set (Postgres integration runs in CI)")
class TestPostgresBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mca_x.pgstore import PgStore, apply_migrations
        cls.applied = apply_migrations(DATABASE_URL)
        cls.store = PgStore(DATABASE_URL)
        cls.tenant = "ci-" + uuid.uuid4().hex[:8]
        cls.store.seed_domains(cls.tenant)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()

    def test_migrations_and_ping(self):
        self.assertTrue(self.store.ping())
        # second run is a no-op (recorded in schema_migrations)
        from mca_x.pgstore import apply_migrations
        self.assertEqual(apply_migrations(DATABASE_URL), [])

    def test_record_envelope_pgvector_search_filters(self):
        s, t = self.store, self.tenant
        s.create_entity({"entity_id": f"ent-{t}", "name": "Zephyr System",
                         "domain_id": "general_knowledge"}, tenant=t)
        rec = s.create_record({
            "record_id": f"pg-{t}-1", "domain_id": "general_knowledge",
            "content": "Zephyr system rating is 42 units under verified protocol.",
            "epistemic_status": "OBSERVED", "entity_ids": [f"ent-{t}"],
            "provenance": {"source_id": "pg-src", "source_type": "report"},
            "valid_from": "2025-01-01"}, tenant=t)
        self.assertEqual(rec["metadata_envelope"]["provenance"]["source_id"], "pg-src")
        s.create_record({
            "record_id": f"pg-{t}-2", "domain_id": "general_knowledge",
            "content": "Zephyr system rating is 99 units, disputed claim.",
            "epistemic_status": "CONTRADICTED",
            "provenance": {"source_id": "pg-src-2", "source_type": "report"}},
            tenant=t)
        result = s.search_embeddings(query="zephyr system rating", tenant=t, top_k=5)
        ids = [h["record_id"] for h in result["hits"]]
        self.assertIn(f"pg-{t}-1", ids)
        self.assertNotIn(f"pg-{t}-2", ids)  # contradicted filtered in SQL
        hit = result["hits"][0]
        self.assertEqual(hit["citation"]["source_id"], "pg-src")
        self.assertEqual(result["backend"], "postgres+pgvector")
        # metadata filters
        self.assertEqual(s.search_embeddings(
            query="zephyr", tenant=t, source_id="nope")["hits"], [])
        self.assertTrue(s.search_embeddings(
            query="zephyr", tenant=t, as_of="2026-01-01")["hits"])

    def test_retrieval_and_lifecycle_on_postgres(self):
        from mca_x import retrieval
        s, t = self.store, self.tenant
        result = retrieval.search(s, "zephyr system rating", tenant=t, top_k=5)
        self.assertTrue(result["results"])
        self.assertIn("metadata_envelope", result["results"][0])
        s.set_epistemic_status(f"pg-{t}-1", "VERIFIED", tenant=t)
        self.assertEqual(s.get_envelope(f"pg-{t}-1", tenant=t)["epistemic_status"],
                         "VERIFIED")
        counts = s.counts(t)
        self.assertGreaterEqual(counts["embeddings"], 2)
        exported = s.export_tenant(t)
        self.assertTrue(exported["embeddings"])

    def test_mxmf_fabric_on_postgres(self):
        """v0.5.0: fabric parity on pg — put/get/tier/manifest search/
        consolidation/metrics/artifacts, segments as BYTEA rows."""
        from mca_x.mxmf import MemoryFabric, specialized
        s, t = self.store, self.tenant
        fabric = MemoryFabric(s)
        self.assertEqual(fabric.backend, "postgres")
        rec = s.create_record({
            "record_id": f"pg-{t}-mx", "domain_id": "physics",
            "content": "Pendulum period depends on length and gravity.",
            "epistemic_status": "OBSERVED", "entity_ids": ["pendulum"],
            "provenance": {"source_id": "pg-mxmf"},
            "valid_from": "2025-01-01"}, tenant=t)
        obj = fabric.archive_record(rec["record_id"], tenant=t)
        got = fabric.get(obj["object_id"], t)
        self.assertIn(b"Pendulum", got["data"])
        self.assertEqual(got["citation"]["source_id"], "pg-mxmf")
        hits = fabric.search_manifest(
            tenant=t, domain_id="physics", entity_id="pendulum",
            epistemic_status="OBSERVED", as_of="2026-01-01",
            text="pendulum")
        self.assertEqual(len(hits), 1)
        self.assertEqual(fabric.search_manifest(
            tenant=t, epistemic_status="HYPOTHETICAL"), [])
        moved = fabric.move_tier(obj["object_id"], "T3", t)
        self.assertEqual(moved["storage"]["tier"], "T3")
        self.assertIn("Pendulum",
                      fabric.retrieve_record_context(obj["object_id"], t)
                      ["context_line"])
        repo = specialized.ModelArtifactRepository(fabric, chunk_size=1024)
        base = b"weights-" * 500
        repo.store_version("m", "v1", base, tenant=t, licence="MIT")
        changed = bytearray(base); changed[10:20] = b"Z" * 10
        repo.store_version("m", "v2", bytes(changed), tenant=t,
                           base_version="v1")
        self.assertEqual(repo.reconstruct("m", "v2", t), bytes(changed))
        fabric.consolidate(t)
        metrics = fabric.metrics(t)
        self.assertGreaterEqual(
            sum(metrics["objects_by_tier"].values()), 1)
        self.assertTrue(fabric.verify_integrity(t)["verified"] >= 1)
        self.assertTrue(any("mxmf" in line
                            for line in fabric.prometheus_lines(t)))

    def test_hdc_and_routing_consent_on_postgres(self):
        from mca_x import routing
        s, t = self.store, self.tenant
        binding = s.store_hdc_binding({
            "role_filler": {"subject": "pendulum", "property": "period"},
            "epistemic_status": "OBSERVED",
            "provenance": {"source_id": "pg-hdc"}}, tenant=t)
        self.assertEqual(binding["status"], "supported")
        result = s.query_hdc({
            "binding_id": binding["binding_id"], "role": "subject",
            "candidates": ["pendulum", "gravity", "length"]}, tenant=t)
        self.assertEqual(result["results"][0]["symbol"], "pendulum")
        refused = routing.collect_example(s, "orbit nebula", "physics",
                                          tenant=t, consent=False)
        self.assertFalse(refused["collected"])
        accepted = routing.collect_example(s, "orbit nebula", "physics",
                                           tenant=t, consent=True)
        self.assertTrue(accepted["collected"])

    def test_zz_mxmf_rollback_and_reinit(self):
        """Rollback drops MXMF tables + migration record; re-init
        reapplies 003 and the fabric works again. Runs last (zz)."""
        from mca_x.mxmf import MemoryFabric
        fabric = MemoryFabric(self.store)
        fabric.rollback()
        fabric2 = MemoryFabric(self.store)
        obj = fabric2.put(b"after rollback", tenant=self.tenant,
                          domain_id="physics",
                          provenance={"source_id": "rollback-test"},
                          epistemic_status="OBSERVED")
        self.assertEqual(
            fabric2.get(obj["object_id"], self.tenant)["data"],
            b"after rollback")


if __name__ == "__main__":
    unittest.main()
