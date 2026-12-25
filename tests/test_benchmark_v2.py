"""v0.2.0 tests: structured reranking, graph-expanded ranking, compact
cited context, unsupported-conclusion guard, model-adapter swap, and the
benchmark-v2 five-metric assertion (deterministic)."""
import json, os, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from mca_x import benchmark, orchestrator, retrieval
from mca_x.store import Store, seed_demo

REF = benchmark.REFERENCE_DATE

def bench_store():
    s = Store(":memory:")
    queries = benchmark.build_benchmark_corpus(s)
    return s, queries

class TestReranking(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s, cls.queries = bench_store()
    def search(self, q, **kw):
        kw.setdefault("top_k", 5)
        return retrieval.search(self.s, q["query"], tenant="bench",
                                max_context_tokens=benchmark.CONTEXT_CAP,
                                reference_date=REF, **kw)
    def test_contradicted_and_expired_excluded_hypothetical_demoted(self):
        q = self.queries[0]
        ids = [r["record"]["record_id"] for r in self.search(q)["results"]]
        self.assertNotIn("bench-0-contradicted", ids)
        self.assertNotIn("bench-0-expired", ids)
        self.assertNotIn("bench-0-wrongdomain", ids)
        self.assertEqual(ids[:2], q["relevant"])  # true evidence first
        if "bench-0-hypothetical" in ids:
            self.assertGreater(ids.index("bench-0-hypothetical"), 1)
    def test_include_contradicted_on_request(self):
        q = self.queries[0]
        r = self.search(q, include_contradicted=True, top_k=10)
        # contradicted may surface only when explicitly requested, still demoted
        ids = [x["record"]["record_id"] for x in r["results"]]
        if "bench-0-contradicted" in ids:
            self.assertGreater(ids.index("bench-0-contradicted"), 1)
    def test_historical_query_keeps_expired(self):
        s = Store(":memory:"); seed_demo(s)
        r = retrieval.search(s, "When was Security Advisory SA-1 published relative to the fix?",
                             top_k=5, reference_date="2026-12-25")
        preds = [(x["record"]["attributes"] or {}).get("predicate") for x in r["results"]]
        self.assertIn("published", preds)
    def test_duplicate_suppressed_below_distinct_evidence(self):
        for q in self.queries[:14]:
            ids = [r["record"]["record_id"] for r in self.search(q)["results"]]
            if any(i.endswith("-duplicate") for i in ids):
                dup = next(i for i in ids if i.endswith("-duplicate"))
                for rel in q["relevant"]:
                    if rel in ids:
                        self.assertLess(ids.index(rel), ids.index(dup), q["query"])

class TestGraphExpansionRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s, cls.queries = bench_store()
    def test_multihop_answer_enters_ranking_via_graph(self):
        mh = [q for q in self.queries if q["type"] == "multi_hop"]
        self.assertEqual(len(mh), 10)
        for q in mh:
            r = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                                 reference_date=REF)
            hit = [x for x in r["results"] if x["record"]["record_id"] == q["answer_id"]]
            self.assertTrue(hit, q["query"])
            self.assertGreater(hit[0]["graph_score"], 0)
            self.assertIn("graph", hit[0]["explanation"])
            # without hypergraph expansion the low-overlap answer is missed
            r2 = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                                  reference_date=REF, expand_hypergraph=False)
            self.assertNotIn(q["answer_id"],
                             [x["record"]["record_id"] for x in r2["results"]])

class TestCompactContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s, cls.queries = bench_store()
    def test_compact_context_fewer_tokens_cited(self):
        for q in self.queries[:10]:
            compact = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                                       max_context_tokens=benchmark.CONTEXT_CAP,
                                       reference_date=REF)
            full = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                                    max_context_tokens=benchmark.CONTEXT_CAP,
                                    reference_date=REF, compact_context=False)
            self.assertLess(compact["context_tokens_estimate"],
                            full["context_tokens_estimate"])
            self.assertIn(q["relevant"][0], compact["context"])  # cited by id
            self.assertIn("src:", compact["context"])

class TestUnsupportedGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s, cls.queries = bench_store()
    def test_guarded_claims_cited_and_supported(self):
        q = self.queries[0]
        r = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                             reference_date=REF)
        ans = orchestrator.compose_answer(q["query"], r["results"], guarded=True,
                                          reference_date=REF)
        self.assertFalse(ans["abstained"])
        self.assertEqual(ans["unsupported_rate"], 0.0)
        self.assertEqual(ans["citation_coverage"], 1.0)
        for c in ans["claims"]:
            self.assertTrue(c["record_id"] and c["source_id"])
            self.assertIn(c["epistemic_status"], ("VERIFIED", "OBSERVED", "INFERRED"))
    def test_unguarded_baseline_asserts_unsupported(self):
        q = self.queries[0]
        r = retrieval.search(self.s, q["query"], tenant="bench", top_k=5,
                             reference_date=REF, gated=False, rerank=False,
                             expand_hypergraph=False, compact_context=False,
                             epistemic_temporal_filter=False)
        ans = orchestrator.compose_answer(q["query"], r["results"], guarded=False,
                                          reference_date=REF)
        self.assertGreater(ans["unsupported_rate"], 0.0)
        self.assertEqual(ans["citation_coverage"], 0.0)
    def test_abstains_when_only_hypothetical(self):
        s = Store(":memory:"); s.seed_domains()
        s.create_record({"domain_id":"general_knowledge","record_type":"claim",
            "content":"Zorblax population might be 999999 according to a rumor.",
            "epistemic_status":"HYPOTHETICAL",
            "provenance":{"source_id":"rumor","source_type":"hearsay"}})
        out = orchestrator.query(s, "Zorblax population")
        self.assertTrue(out["abstained"])
        self.assertIn("Insufficient assertable evidence", out["answer"])
        self.assertEqual(out["claims"], [])
        self.assertTrue(out["flagged_evidence"])

class TestAdapterSwapModelIndependence(unittest.TestCase):
    def test_identical_evidence_bundle_two_adapters(self):
        s = Store(":memory:"); seed_demo(s)
        question = "Which dependency vulnerability affects Application A?"
        counts_before = s.counts()
        out_local = orchestrator.query(s, question, model_id="local/extractive-fallback")
        captured = {}
        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                captured["payload"] = json.loads(body)
                resp = json.dumps({"choices":[{"message":{"content":
                    "Dependency X is affected [see cited evidence]."}}],
                    "usage":{"prompt_tokens":10,"completion_tokens":5}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers(); self.wfile.write(resp)
            def log_message(self, *a): pass
        server = HTTPServer(("127.0.0.1", 0), Stub)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old = os.environ.get("MCA_X_LLM_BASE_URL")
        os.environ["MCA_X_LLM_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            out_stub = orchestrator.query(s, question, model_id="openai-compatible/custom")
        finally:
            server.shutdown(); server.server_close()
            if old is None: os.environ.pop("MCA_X_LLM_BASE_URL", None)
            else: os.environ["MCA_X_LLM_BASE_URL"] = old
        # identical evidence bundle + context served to both adapters
        self.assertEqual(out_local["evidence_context"], out_stub["evidence_context"])
        self.assertEqual([e["record_id"] for e in out_local["evidence"]],
                         [e["record_id"] for e in out_stub["evidence"]])
        self.assertIn(out_local["evidence_context"],
                      captured["payload"]["messages"][1]["content"])
        self.assertFalse(out_local["is_llm"]); self.assertTrue(out_stub["is_llm"])
        # memory unchanged by swapping the model underneath
        self.assertEqual(s.counts(), counts_before)

class TestBenchmarkV2(unittest.TestCase):
    def test_mca_x_beats_baseline_five_metrics(self):
        r = benchmark.run_benchmark_v2()
        self.assertGreaterEqual(r["dataset"]["records"], 200)
        self.assertEqual(r["dataset"]["queries"], 40)
        base = r["systems"]["conventional_rag_baseline"]
        mca = r["systems"]["mca_x"]
        self.assertGreater(mca["precision_at_k"], base["precision_at_k"])
        self.assertGreater(mca["provenance_citation_coverage"],
                           base["provenance_citation_coverage"])
        self.assertLess(mca["unsupported_conclusion_rate"],
                        base["unsupported_conclusion_rate"])
        self.assertGreater(mca["multi_hop_accuracy"], base["multi_hop_accuracy"])
        self.assertLess(mca["mean_context_tokens"], base["mean_context_tokens"])
        self.assertGreaterEqual(mca["recall_at_k"], base["recall_at_k"])
        # each ablation degrades its mechanism's metric vs full MCA-X
        abl = r["systems"]
        self.assertLess(abl["ablation_no_domain_gating"]["precision_at_k"],
                        mca["precision_at_k"])
        self.assertLess(abl["ablation_no_hypergraph"]["multi_hop_accuracy"],
                        mca["multi_hop_accuracy"])
        self.assertLess(abl["ablation_no_epistemic_temporal"]["ndcg_at_k"],
                        mca["ndcg_at_k"])
        self.assertGreater(abl["ablation_no_compact_context"]["mean_context_tokens"],
                           mca["mean_context_tokens"])

if __name__ == "__main__":
    unittest.main()
