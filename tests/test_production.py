"""v0.3.0 production tests: fail-closed config, ingestion, SSE, hardening,
real-corpus eval harness mechanics, load smoke primitives."""
import json, os, tempfile, threading, unittest, urllib.request, urllib.error
from mca_x import ingest as ingest_mod, inference
from mca_x.config import ConfigError, Settings
from mca_x.evaluate import evaluate
from mca_x.server import Gateway, make_server
from mca_x.store import Store, seed_demo


class TestFailClosedConfig(unittest.TestCase):
    def test_no_keys_no_dev_mode_refuses(self):
        settings = Settings.from_env({})
        with self.assertRaises(ConfigError):
            settings.validate_startup()

    def test_dev_mode_explicit_and_warned(self):
        settings = Settings.from_env({"MCA_X_DEV_MODE": "1"})
        warnings = settings.validate_startup()
        self.assertTrue(any("AUTHENTICATION DISABLED" in w for w in warnings))

    def test_key_parsing_and_validation(self):
        s = Settings.from_env({"MCA_X_API_KEYS": "long-random-key-123:admin:default"})
        self.assertEqual(s.api_keys["long-random-key-123"], ("admin", "default"))
        with self.assertRaises(ConfigError):
            Settings.from_env({"MCA_X_API_KEYS": "short:admin:default"})
        with self.assertRaises(ConfigError):
            Settings.from_env({"MCA_X_API_KEYS": "long-random-key-123:superuser:default"})
        with self.assertRaises(ConfigError):
            Settings.from_env({"MCA_X_PORT": "not-a-port"})

    def test_gateway_refuses_without_auth(self):
        store = Store(":memory:"); store.seed_domains()
        with self.assertRaises(ConfigError):
            Gateway(store, Settings.from_env({}))


class TestIngestion(unittest.TestCase):
    def setUp(self):
        self.s = Store(":memory:"); self.s.seed_domains()

    def test_ingest_text_chunk_dedup_supersede(self):
        text = ("Zephyr rating protocol paragraph one. " * 40 + "\n\n"
                + "Second section about calibration. " * 40)
        r1 = ingest_mod.ingest_text(self.s, text, source_uri="file:///doc.md",
                                    title="Doc")
        self.assertGreaterEqual(r1["chunks"], 2)
        self.assertFalse(r1["deduped"])
        rec = self.s.get_record(r1["record_ids"][0])
        self.assertEqual(rec["epistemic_status"], "OBSERVED")  # never auto-verified
        self.assertEqual(rec["provenance"]["source_uri"], "file:///doc.md")
        self.assertTrue(rec["metadata_envelope"]["provenance"]["derivation"])
        r2 = ingest_mod.ingest_text(self.s, text, source_uri="file:///doc.md")
        self.assertTrue(r2["deduped"])  # hash dedup no-op
        changed = text.replace("rating", "score")
        r3 = ingest_mod.ingest_text(self.s, changed, source_uri="file:///doc.md")
        self.assertFalse(r3["deduped"])
        self.assertTrue(r3["superseded"])  # old chunks temporally superseded
        old = self.s.get_record(r3["superseded"][0])
        self.assertTrue(old["archived"])
        self.assertIsNotNone(old["superseded_by"])
        self.assertEqual(old["metadata_envelope"]["temporal"]["superseded_by"],
                         old["superseded_by"])

    def test_ingest_directory_formats(self):
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "a.md"), "w").write("# Alpha\n\nAlpha zephyr content.")
            open(os.path.join(td, "b.html"), "w").write(
                "<html><head><title>Beta</title><script>evil()</script></head>"
                "<body><p>Beta zephyr content.</p></body></html>")
            open(os.path.join(td, "c.csv"), "w").write("name,value\nzephyr,42\n")
            open(os.path.join(td, "d.json"), "w").write('{"zephyr": {"rating": 42}}')
            result = ingest_mod.ingest_path(self.s, td)
            self.assertEqual(result["files"], 4)
            self.assertGreaterEqual(result["chunks_created"], 4)
            from mca_x import retrieval
            hits = retrieval.search(self.s, "alpha zephyr content")["results"]
            self.assertTrue(hits)
            self.assertTrue(hits[0]["metadata_envelope"]["provenance"]["source_uri"])

    def test_ingest_url_provenance(self):
        def fetcher(url):
            return (b"<html><head><title>Page</title></head><body>"
                    b"<p>Gamma zephyr fetched content.</p></body></html>",
                    "text/html")
        result = ingest_mod.ingest_url(self.s, "https://example.org/page",
                                       fetcher=fetcher)
        rec = self.s.get_record(result["record_ids"][0])
        self.assertEqual(rec["provenance"]["source_uri"], "https://example.org/page")
        self.assertIn("retrieved_at", rec["provenance"])
        self.assertEqual(rec["attributes"]["document_hash"], result["document_hash"])

    def test_ingest_never_verifies(self):
        with self.assertRaises(Exception):
            ingest_mod.ingest_text(self.s, "x", source_uri="file:///x",
                                   epistemic_status="VERIFIED")


class TestStreamingAndHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["MCA_X_DEV_MODE"] = "1"
        os.environ["MCA_X_CORS_ORIGINS"] = "https://allowed.example"
        cls.server = make_server("127.0.0.1", 0, ":memory:", seed=True)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        os.environ.pop("MCA_X_DEV_MODE", None)
        os.environ.pop("MCA_X_CORS_ORIGINS", None)

    def call(self, method, path, body=None, headers=None, raw=False):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read().decode()
                return resp.status, (data if raw else json.loads(data)), resp.headers
        except urllib.error.HTTPError as e:
            data = e.read().decode()
            return e.code, (data if raw else json.loads(data)), e.headers

    def test_ready_and_prometheus(self):
        status, body, _ = self.call("GET", "/api/v1/ready")
        self.assertEqual(status, 200)
        self.assertEqual(body["checks"]["database"], "ok")
        self.assertIn("embedding_provider", body["checks"])
        status, text, headers = self.call("GET", "/api/v1/metrics/prometheus", raw=True)
        self.assertEqual(status, 200)
        self.assertIn("mca_x_requests_total", text)
        self.assertIn("text/plain", headers.get("Content-Type"))

    def test_security_headers_and_cors(self):
        status, _body, headers = self.call(
            "GET", "/api/v1/health", headers={"Origin": "https://allowed.example"})
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("Access-Control-Allow-Origin"),
                         "https://allowed.example")
        _s, _b, headers = self.call(
            "GET", "/api/v1/health", headers={"Origin": "https://evil.example"})
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def test_embeddings_search_endpoint(self):
        status, body, _ = self.call("POST", "/api/v1/embeddings/search",
                                    {"query": "dependency vulnerability", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertTrue(body["hits"])
        self.assertIn("metadata_envelope", body["hits"][0])
        self.assertIn("citation", body["hits"][0])

    def test_ingest_endpoint_and_query_citations(self):
        status, body, _ = self.call("POST", "/api/v1/ingest", {
            "text": "Delta zephyr ingestion endpoint content for citation checks.",
            "source_uri": "test://delta"})
        self.assertEqual(status, 201)
        status, body, _ = self.call("POST", "/api/v1/reasoning/query",
                                    {"query": "delta zephyr ingestion citation"})
        self.assertEqual(status, 200)
        self.assertTrue(body["evidence"])

    def test_sse_streaming(self):
        status, text, headers = self.call(
            "POST", "/api/v1/inference/generate",
            {"prompt": "hello", "stream": True}, raw=True)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type"))
        events = [json.loads(line[6:]) for line in text.splitlines()
                  if line.startswith("data: ")]
        self.assertTrue(any(e["type"] == "delta" for e in events))
        self.assertEqual(events[-1]["type"], "done")
        self.assertFalse(events[-1]["is_llm"])  # labelled fallback, not an LLM

    def test_request_size_limit(self):
        # Raw socket: declare an oversized body; server must reject 413
        # from Content-Length without reading the payload.
        import socket
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(b"POST /api/v1/memory/search HTTP/1.1\r\n"
                         b"Host: localhost\r\nContent-Type: application/json\r\n"
                         b"Content-Length: 2000000\r\nConnection: close\r\n\r\n{}")
            response = sock.recv(4096).decode(errors="replace")
        self.assertIn("413", response.splitlines()[0])


class TestEvalHarness(unittest.TestCase):
    def test_real_format_corpus_qrels(self):
        with tempfile.TemporaryDirectory() as td:
            corpus = os.path.join(td, "corpus.jsonl")
            queries = os.path.join(td, "queries.jsonl")
            qrels = os.path.join(td, "qrels.tsv")
            with open(corpus, "w") as f:
                f.write(json.dumps({"_id": "d1", "title": "Zephyr rating",
                                    "text": "The zephyr system rating is 42 units."}) + "\n")
                f.write(json.dumps({"_id": "d2", "title": "Ocean tides",
                                    "text": "Ocean tides follow the moon cycle."}) + "\n")
            with open(queries, "w") as f:
                f.write(json.dumps({"_id": "q1", "text": "zephyr system rating"}) + "\n")
            with open(qrels, "w") as f:
                f.write("query-id\tcorpus-id\tscore\nq1\td1\t1\n")
            result = evaluate(corpus, queries, qrels)
            mca = result["systems"]["mca_x"]
            self.assertEqual(mca["metadata_completeness"], 1.0)
            self.assertGreater(mca["recall_at_k"], 0)


if __name__ == "__main__":
    unittest.main()
