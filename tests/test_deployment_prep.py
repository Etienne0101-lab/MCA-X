"""v0.12.0 deployment-prep: ranked profile defaults, screening
defect regression, deployment package invariants."""
import pathlib
import time
import unittest

from mca_x.mxmf import codecs
from mca_x.store import Store
from mca_x.mxmf.fabric import MemoryFabric, TIER_CODEC

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestRankedProfiles(unittest.TestCase):
    def test_profile_defaults_match_ranking(self):
        # Highest-ranking measured architecture per profile
        # (docs/BENCHMARKS.md v0.12.0 ranking table).
        self.assertEqual(codecs.PROFILES["BALANCED"]["bytes"],
                         "neural-arith")
        self.assertEqual(codecs.PROFILES["DENSITY"]["bytes"],
                         "neural-arith")
        self.assertTrue(codecs.PROFILES["BALANCED"]["dictionary"])
        self.assertTrue(codecs.PROFILES["DENSITY"]["dictionary"])
        # Superiority gate not passed broadly: ARCHIVAL stays lzma.
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        self.assertEqual(
            codecs.PROFILES["ARCHIVAL"]["archival_candidate"],
            "neural-arith")
        self.assertEqual(codecs.PROFILES["RESPONSIVENESS"]["bytes"],
                         "identity")
        self.assertEqual(codecs.PROFILES["LOW-POWER-EDGE"]["bytes"],
                         "zlib")
        self.assertEqual(TIER_CODEC["T3"][0], "neural-arith")
        self.assertEqual(TIER_CODEC["T4"][0], "lzma")

    def test_balanced_round_trip_and_fallback_recorded(self):
        data = (b"epistemic temporal provenance metadata " * 400)
        enc, meta = codecs.encode_with_policy(
            data, "bytes", "exact", profile="BALANCED")
        self.assertEqual(codecs.decode_with_meta(enc, meta), data)
        if codecs.REGISTRY["neural-arith"].available():
            self.assertEqual(meta["codec"], "neural-arith")
            self.assertEqual(meta["params"]["mode"], "unified")
        else:  # honest fallback, recorded in metadata
            self.assertEqual(meta["codec"], "zlib")

    def test_dictionary_default_on_for_fabric_profiles(self):
        store = Store(":memory:"); store.seed_domains()
        fabric = MemoryFabric(store, profile="BALANCED")
        doc = (b"immune memory dictionary antibody segment " * 300)
        for i in range(3):
            fabric.put(doc + str(i).encode(),
                       domain_id="scientific_research",
                       memory_type="semantic", fidelity="exact",
                       tier="T2",
                       provenance={"source_id": f"d{i}",
                                   "source_type": "file"},
                       epistemic_status="OBSERVED")
        fabric.train_dictionary("default")
        obj = fabric.put(doc + b"held-out",
                         domain_id="scientific_research",
                         memory_type="semantic", fidelity="exact",
                         tier="T2",
                         provenance={"source_id": "held",
                                     "source_type": "file"},
                         epistemic_status="OBSERVED")
        # Dictionary path considered by default (primed or recorded
        # not-beneficial / native-unavailable), never silent.
        params = obj["compression"]["params"]
        self.assertTrue(
            params.get("dictionary") in ("not-beneficial",
                                         "native-unavailable")
            or obj["compression"]["codec"] == "neural-arith")


class TestScreeningDefect(unittest.TestCase):
    def test_repetitive_unified_encode_does_not_collapse(self):
        # Regression: docs-1MB unified encode collapsed to
        # 0.86 MB/s via screened LZ DP on repetitive input while
        # bwt ran 8.10 MB/s. Cost-bounded trial must keep unified
        # in bwt class (generous CI margin: >2 MB/s at 512 KiB
        # when native present; exactness always).
        if not codecs.REGISTRY["neural-arith"].available():
            self.skipTest("native accelerator not built")
        chunk = (b"def handler(request): return provenance("
                 b"epistemic_status, temporal_validity)  # MCA-X\n")
        data = (chunk * (524288 // len(chunk) + 1))[:524288]
        t0 = time.perf_counter()
        enc, meta = codecs.encode_with_policy(
            data, "bytes", "exact", requested="neural-arith",
            params={"mode": "unified"})
        dt = time.perf_counter() - t0
        self.assertEqual(codecs.decode_with_meta(enc, meta), data)
        self.assertGreater(len(data) / dt / 1e6, 2.0,
                           f"unified encode collapsed: "
                           f"{len(data)/dt/1e6:.2f} MB/s")
        self.assertGreater(len(data) / len(enc), 3.0)


class TestDeploymentPackage(unittest.TestCase):
    def test_env_example_complete(self):
        env = (ROOT / ".env.example").read_text()
        for name in ("MCA_X_API_KEYS", "MCA_X_DOMAIN",
                     "POSTGRES_PASSWORD", "DATABASE_URL",
                     "NVIDIA_API_KEY", "MINIMAX_API_KEY",
                     "MCA_X_EMBEDDING_BASE_URL",
                     "MCA_X_EMBEDDING_MODEL", "MXMF_PROFILE",
                     "MXMF_ENCRYPTION_KEY"):
            self.assertIn(name, env)

    def test_compose_and_dockerfile_invariants(self):
        compose = (ROOT / "docker-compose.yml").read_text()
        for needle in ("pgvector/pgvector:pg16", "caddy:2-alpine",
                       "MXMF_PROFILE", "no-new-privileges",
                       "service_healthy"):
            self.assertIn(needle, compose)
        dockerfile = (ROOT / "Dockerfile").read_text()
        for needle in ("build_native.py", "USER mcax",
                       "HEALTHCHECK", "production"):
            self.assertIn(needle, dockerfile)

    def test_deploy_dry_run_and_runbook(self):
        deploy = (ROOT / "scripts/deploy.sh").read_text()
        self.assertIn("--dry-run", deploy)
        runbook = (ROOT / "docs/DEPLOYMENT.md").read_text()
        for needle in ("STEPHEN-ONLY", "deploy.sh --dry-run",
                       "Oracle", "rollback", "create-key"):
            self.assertIn(needle, runbook)


if __name__ == "__main__":
    unittest.main()
