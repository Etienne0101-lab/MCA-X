"""MCA-X v0.5.0 build-out tests: neural arithmetic coding, KVTC,
learned-routing gate, tensor/HDC promotion + persistence, scale
exactness, manifest SQL parity. Postgres parity lives in
tests/test_postgres_integration.py (DATABASE_URL-gated)."""
import os
import random
import unittest

from mca_x import embeddings as emb
from mca_x import retrieval, routing
from mca_x.mxmf import codecs, kvtc, neural_arith, specialized
from mca_x.mxmf.fabric import MemoryFabric
from mca_x.store import Store
from mca_x.util import ValidationError

DOC = open(os.path.join(os.path.dirname(__file__), "..", "docs",
                        "MXMF.md"), "rb").read()


class NeuralArithTests(unittest.TestCase):
    def roundtrip(self, data):
        encoded, params = neural_arith.encode(data)
        self.assertEqual(neural_arith.decode(encoded, params), data)
        return encoded

    def test_empty_and_one_byte(self):
        self.roundtrip(b"")
        self.roundtrip(b"x")

    def test_repetitive_compresses(self):
        encoded = self.roundtrip(b"a" * 1000)
        self.assertLess(len(encoded), 200)

    def test_random_exact(self):
        rng = random.Random(42)
        self.roundtrip(bytes(rng.randrange(256) for _ in range(512)))

    def test_real_doc_text_exact_and_compresses(self):
        sample = DOC[:4096]
        encoded = self.roundtrip(sample)
        self.assertLess(len(encoded), len(sample))

    def test_corruption_detected(self):
        encoded, _ = neural_arith.encode(b"integrity matters here. " * 40)
        bad = bytearray(encoded)
        bad[-3] ^= 0xFF
        with self.assertRaises(ValidationError):
            neural_arith.decode(bytes(bad))

    def test_truncation_and_bad_magic(self):
        encoded, _ = neural_arith.encode(b"hello world " * 30)
        with self.assertRaises(ValidationError):
            neural_arith.decode(encoded[:len(encoded) // 2])
        with self.assertRaises(ValidationError):
            neural_arith.decode(b"XXXX" + encoded[4:])

    def test_input_cap(self):
        with self.assertRaises(ValidationError):
            neural_arith.encode(b"x" * (neural_arith.MAX_INPUT_BYTES + 1))

    def test_pinned_params_mismatch_refused(self):
        encoded, params = neural_arith.encode(b"pinned " * 50)
        wrong = dict(params, seed=1)
        with self.assertRaises(ValidationError):
            neural_arith.decode(encoded, wrong)

    def test_registry_experimental_archival_never_auto_selected(self):
        codec = codecs.REGISTRY["neural-arith"]
        self.assertFalse(codec.lossy)
        self.assertEqual(codec.compatibility, "experimental-archival")
        # v0.12.0 ranked defaults: BALANCED/DENSITY bytes default
        # to neural-arith; ARCHIVAL never auto-selects it (gate).
        self.assertEqual(codecs.PROFILES["BALANCED"]["bytes"],
                         "neural-arith")
        self.assertEqual(codecs.PROFILES["DENSITY"]["bytes"],
                         "neural-arith")
        self.assertNotEqual(codecs.PROFILES["ARCHIVAL"]["bytes"],
                            "neural-arith")
        for profile in codecs.PROFILES.values():
            self.assertNotEqual(profile.get("structured"), "neural-arith")
        status = specialized.NeuralArchiveEngine().status()
        self.assertFalse(status["auto_selected"])
        self.assertTrue(status["exact_lossless"])

    def test_explicit_codec_use_via_fabric(self):
        store = Store(":memory:"); store.seed_domains()
        fabric = MemoryFabric(store)
        data = b"archival neural payload. " * 30
        obj = fabric.put(data, codec="neural-arith", tier="T4",
                         domain_id="physics",
                         provenance={"source_id": "test"},
                         epistemic_status="OBSERVED")
        self.assertEqual(fabric.get(obj["object_id"])["data"], data)
        store.close()


def _doc_vectors(n, chunk=160):
    # Fixed fixture text (not docs/MXMF.md): the KVTC error bounds
    # must not drift when documentation changes. Structured,
    # varied-but-related chunks like real doc text.
    topics = [
        "memory fabric compression provenance epistemic metadata",
        "neural arithmetic coding optimal parsing ratio decode",
        "hypergraph retrieval temporal causal relational dimensions",
        "vector quantization recall embedding derivative canonical",
        "deployment security authentication tenant isolation audit",
        "consolidation tiering manifest selective retrieval objects",
    ]
    chunks = []
    for i in range(400):
        topic = topics[i % len(topics)]
        chunks.append(
            f"section {i} {topic} record {i * 7 % 131} "
            f"evidence quality {i % 5} domain {topics[(i + 2) % 6]} "
            f"measurement {i * 13 % 97} verified exact lossless "
            f"profile budget allocation error bounds attention")
    vectors = [emb.hashing_embedding(c) for c in chunks]
    while len(vectors) < n:
        vectors = vectors + vectors
    return vectors[:n]


class KVTCTests(unittest.TestCase):
    def test_pca_and_bit_allocation_invariants(self):
        vectors = _doc_vectors(128)
        mean, components, eigenvalues = kvtc.pca_basis(vectors)
        self.assertEqual(len(mean), 64)
        self.assertTrue(all(eigenvalues[i] >= eigenvalues[i + 1]
                            for i in range(len(eigenvalues) - 1)))
        bits = kvtc.allocate_bits(eigenvalues, 4.0)
        self.assertLessEqual(sum(bits) / len(bits), 4.0 + 1e-9)
        self.assertTrue(all(0 <= b <= 8 for b in bits))

    def test_attention_error_bounds_by_profile(self):
        vectors = _doc_vectors(272)
        keys, values, queries = vectors[:128], vectors[128:256], vectors[256:272]
        errors = {}
        for profile in ("high", "balanced", "density", "archival"):
            row = kvtc.evaluate_kv(keys, values, queries, profile)
            errors[profile] = row["relative_frobenius_error"]
            self.assertGreater(row["ratio"], 1.0)
            self.assertGreater(row["mean_output_cosine"], 0.85)
        self.assertLess(errors["high"], errors["balanced"])
        self.assertLess(errors["balanced"], errors["density"])
        self.assertLess(errors["high"], 0.05)

    def test_session_cache_kvtc_and_exact_fallback(self):
        vectors = _doc_vectors(128)
        cache = specialized.SessionKVCache(mode="kvtc", profile="balanced")
        put = cache.put("s1", 0, vectors[:64], vectors[64:128])
        self.assertEqual(put["mode"], "kvtc")
        got = cache.get("s1", 0)
        self.assertEqual(len(got["keys"]), 64)
        self.assertEqual(got["metadata"]["mode"], "kvtc")
        exact = specialized.SessionKVCache(exact=True)
        exact.put("s1", 0, vectors[:8], vectors[8:16])
        got_exact = exact.get("s1", 0)
        for a, b in zip(got_exact["keys"][0], vectors[0]):
            self.assertAlmostEqual(a, b, places=6)

    def test_concurrent_sessions_and_eviction(self):
        vectors = _doc_vectors(64)
        cache = specialized.SessionKVCache(mode="kvtc", budget_bytes=200_000)
        for s in range(6):
            cache.put(f"session-{s}", 0, vectors[:32], vectors[32:64])
        stats = cache.stats()
        self.assertLessEqual(stats["stored_bytes"], 200_000)
        self.assertIn("KVTC algorithm", stats["label"])
        status = specialized.kvtc_status()
        self.assertEqual(status["status"],
                         "algorithm_components_implemented")
        self.assertIn("local model runtime", status["host_exception"])


class RoutingGateTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:"); self.store.seed_domains()
        self.domains = self.store.list_domains()

    def tearDown(self):
        self.store.close()

    def _examples(self, phys, chem, p_label="physics", c_label="chemistry"):
        out = [{"query": q + f" case{i}", "domain_id": p_label}
               for i, q in enumerate(phys * 8)]
        out += [{"query": q + f" case{i}", "domain_id": c_label}
                for i, q in enumerate(chem * 8)]
        return out

    def test_gate_enables_when_learned_beats_deterministic(self):
        examples = self._examples(
            ["orbit telescope starlight redshift nebula comet",
             "nebula comet orbit starlight telescope redshift",
             "starlight redshift orbit nebula telescope comet",
             "telescope nebula comet redshift starlight orbit"],
            ["titration beaker flask solvent precipitate pipette",
             "beaker flask titration solvent pipette precipitate",
             "solvent precipitate titration beaker flask pipette",
             "flask pipette beaker precipitate titration solvent"])
        gate = routing.RoutingGate()
        evaluation = gate.refresh(examples, self.domains)
        self.assertTrue(gate.enabled, evaluation)
        self.assertGreater(evaluation["learned_accuracy"],
                           evaluation["deterministic_accuracy"])
        prediction = gate.predict("nebula starlight orbit", self.domains)
        self.assertEqual(prediction["domain_id"], "physics")
        self.assertIn("gate-approved", prediction["router"])

    def test_gate_auto_disables_on_regression(self):
        gate = routing.RoutingGate()
        gate.refresh(self._examples(
            ["orbit telescope starlight redshift nebula comet"] * 4,
            ["titration beaker flask solvent precipitate pipette"] * 4),
            self.domains)
        self.assertTrue(gate.enabled)
        # Keyword-rich examples: deterministic is perfect, learned merely
        # ties -> margin not met -> auto-disable.
        evaluation = gate.refresh(self._examples(
            ["force energy momentum velocity shared filler alpha beta"] * 4,
            ["acid molecule compound catalyst shared filler alpha beta"] * 4),
            self.domains)
        self.assertFalse(gate.enabled)
        self.assertIn("auto-disabled", evaluation["decision"])

    def test_gate_insufficient_examples_stays_deterministic(self):
        gate = routing.RoutingGate()
        evaluation = gate.refresh(
            [{"query": "orbit nebula", "domain_id": "physics"}],
            self.domains)
        self.assertFalse(gate.enabled)
        self.assertIn("insufficient", evaluation["decision"])

    def test_consent_required_for_collection(self):
        refused = routing.collect_example(
            self.store, "orbit nebula query", "physics", consent=False)
        self.assertFalse(refused["collected"])
        self.assertEqual(len(self.store.routing_examples()), 0)
        accepted = routing.collect_example(
            self.store, "orbit nebula query", "physics", consent=True)
        self.assertTrue(accepted["collected"])
        self.assertEqual(len(self.store.routing_examples()), 1)

    def test_plan_uses_gate_when_enabled(self):
        examples = self._examples(
            ["orbit telescope starlight redshift nebula comet"] * 4,
            ["titration beaker flask solvent precipitate pipette"] * 4)
        gate = routing.RoutingGate()
        gate.refresh(examples, self.domains)
        plan = retrieval.plan_query("nebula starlight orbit", self.domains,
                                    routing_gate=gate)
        self.assertEqual(plan["activated_domains"][0], "physics")
        self.assertIn("learned", plan["router"])


class TensorHDCPromotionTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:"); self.store.seed_domains()

    def tearDown(self):
        self.store.close()

    def test_tensor_supported_status(self):
        t = self.store.store_tensor(
            {"data": [[1.0, 2.0], [3.0, 4.0]], "representation": "int8"})
        self.assertFalse(t["experimental"])
        self.assertEqual(t["status"], "supported")

    def test_hdc_binding_persistence_and_unbind(self):
        rec = self.store.create_record({
            "domain_id": "physics",
            "content": "Pendulum period depends on length.",
            "epistemic_status": "OBSERVED",
            "provenance": {"source_id": "test"},
            "entity_ids": ["pendulum"]})
        binding = self.store.store_hdc_binding({
            "record_id": rec["record_id"],
            "role_filler": {"subject": "pendulum", "property": "period",
                            "unit": "seconds"}})
        self.assertEqual(binding["status"], "supported")
        self.assertEqual(
            binding["metadata_envelope"]["epistemic_status"], "OBSERVED")
        fetched = self.store.get_hdc_binding(binding["binding_id"])
        self.assertEqual(fetched["vector"], binding["vector"])
        result = self.store.query_hdc({
            "binding_id": binding["binding_id"], "role": "subject",
            "candidates": ["pendulum", "gravity", "length", "seconds"]})
        self.assertEqual(result["results"][0]["symbol"], "pendulum")
        self.assertEqual(result["metadata_hash"], binding["metadata_hash"])


class ScaleExactnessTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:"); self.store.seed_domains()
        text = DOC.decode("utf-8", "replace")
        chunks = [text[i:i + 240] for i in range(0, len(text), 240)
                  if len(text[i:i + 240]) > 80]
        for n in range(600):
            self.store.create_record({
                "record_id": f"scale-{n}",
                "domain_id": "scientific_research",
                "content": chunks[n % len(chunks)] + f" [chunk {n}]",
                "epistemic_status": "OBSERVED",
                "provenance": {"source_id": "MXMF.md",
                               "source_type": "file"}}, tenant="scale")

    def tearDown(self):
        self.store.close()

    def test_vector_search_exact_vs_brute_force(self):
        query = "memory fabric compression provenance"
        result = self.store.search_embeddings(
            query=query, tenant="scale", top_k=8)
        self.assertEqual(result["candidates_scanned"], 600)
        self.assertLessEqual(result["candidates_materialized"], 16)
        # Brute force over every stored vector, independently computed.
        qvec = emb.embed(query, "euclidean-hash-v1")["vector"]
        brute = []
        for row in self.store.embedding_rows("scale", "euclidean-hash-v1"):
            brute.append((emb.cosine(qvec, row["vector"]),
                          row["record_id"]))
        brute.sort(key=lambda t: -t[0])
        self.assertEqual([h["record_id"] for h in result["hits"]],
                         [rid for _s, rid in brute[:8]])

    def test_retrieval_prefilter_overlap_measured(self):
        query = "memory fabric compression provenance epistemic metadata"
        bounded = retrieval.search(self.store, query, tenant="scale",
                                   top_k=8)
        brute = retrieval.search(self.store, query, tenant="scale",
                                 top_k=8, candidate_limit=None)
        bounded_ids = {r["record"]["record_id"] for r in bounded["results"]}
        brute_ids = {r["record"]["record_id"] for r in brute["results"]}
        overlap = len(bounded_ids & brute_ids) / max(1, len(brute_ids))
        self.assertGreaterEqual(overlap, 0.5)


class ManifestParityTests(unittest.TestCase):
    def test_sql_manifest_matches_python_semantics(self):
        store = Store(":memory:"); store.seed_domains()
        fabric = MemoryFabric(store)
        fabric.put(b"alpha pendulum gravity", domain_id="physics",
                   epistemic_status="OBSERVED", entity_ids=["pendulum"],
                   provenance={"source_id": "a"})
        fabric.put(b"beta acid titration", domain_id="chemistry",
                   epistemic_status="INFERRED", entity_ids=["acid"],
                   provenance={"source_id": "b"})
        fabric.put(b"gamma pendulum period", domain_id="physics",
                   epistemic_status="VERIFIED", entity_ids=["pendulum"],
                   provenance={"source_id": "c"})
        hits = fabric.search_manifest(domain_id="physics",
                                      entity_id="pendulum")
        self.assertEqual(len(hits), 2)
        hits = fabric.search_manifest(epistemic_status="INFERRED")
        self.assertEqual(len(hits), 1)
        hits = fabric.search_manifest(text="chemistry")
        self.assertEqual(len(hits), 1)
        hits = fabric.search_manifest(text="physics%")
        self.assertEqual(len(hits), 0)  # LIKE wildcards escaped
        store.close()


if __name__ == "__main__":
    unittest.main()
