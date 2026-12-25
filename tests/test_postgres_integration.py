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


if __name__ == "__main__":
    unittest.main()
