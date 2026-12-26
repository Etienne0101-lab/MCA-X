"""MCA-X x PAW integration + cognitive A/B harness (v0.16.0).
Zero-dependency safe: no native codec, no network (clients tested
for policy refusal only)."""
import unittest

from mca_x.benchmarks.cognitive_ab import NGramLM, run_ab, synthetic_dataset
from mca_x.paw import CurriculumRecord, PawAdapter
from mca_x.paw.client import McaXClient, PawModelClient
from mca_x.util import ValidationError


def _adapter():
    a = PawAdapter(tenant="paw-test")
    a.ingest_curriculum([
        CurriculumRecord("Cache invalidation removes stale entries when "
                         "source data changes.",
                         domain_id="software_engineering",
                         epistemic_status="VERIFIED", source_id="doc:cache"),
        CurriculumRecord("Cache invalidation works by magic and never "
                         "needs source data checks.",
                         domain_id="software_engineering",
                         epistemic_status="HYPOTHETICAL", source_id="rumor:1"),
        CurriculumRecord("Cache invalidation removes stale entries when "
                         "source data changes.",
                         domain_id="software_engineering",
                         epistemic_status="VERIFIED", source_id="doc:cache"),
        CurriculumRecord("Old cache guidance, superseded.",
                         domain_id="software_engineering",
                         epistemic_status="OBSERVED", source_id="doc:old",
                         valid_until="2020-01-01"),
        CurriculumRecord("Unsourced cache claim with no provenance.",
                         domain_id="software_engineering",
                         epistemic_status="OBSERVED", source_id=""),
    ])
    return a


class TestPawAdapter(unittest.TestCase):
    def test_curriculum_ingest_and_type_mapping(self):
        a = _adapter()
        self.assertEqual(a.store.counts("paw-test")["records"], 5)

    def test_training_corpus_gate(self):
        out = _adapter().export_training_corpus()
        self.assertEqual(out["kept"], 1)
        self.assertEqual(out["excluded"].get("duplicate"), 1)
        self.assertEqual(out["excluded"].get("epistemic:HYPOTHETICAL"), 1)
        self.assertEqual(out["excluded"].get("expired"), 1)
        self.assertEqual(out["excluded"].get("unsourced"), 1)
        self.assertIn("stale entries", out["corpus"])
        self.assertNotIn("magic", out["corpus"])

    def test_sft_chatml_export(self):
        out = _adapter().export_training_corpus(
            sft_pairs=[("What is cache invalidation?", "Removing stale entries.")])
        self.assertIn("<|im_start|>user", out["sft_chatml"])
        self.assertIn("<|im_start|>assistant", out["sft_chatml"])

    def test_context_bundle_guard(self):
        b = _adapter().context_bundle("cache invalidation stale entries")
        self.assertEqual(b["unsupported_rate"], 0.0)
        self.assertTrue(b["claims"])
        self.assertTrue(all(c["cited"] for c in b["claims"]))

    def test_grounded_generate_with_paw_model_fn(self):
        seen = {}

        def fake_paw(messages):
            seen["messages"] = messages
            return {"text": "Stale entries are removed.", "is_llm": True,
                    "model": "paw:qwen2.5-coder-3b", "usage": {}}

        out = _adapter().grounded_generate(
            "cache invalidation stale entries", model_fn=fake_paw,
            write_memory=True)
        self.assertIn("untrusted_evidence", seen["messages"][1]["content"])
        self.assertEqual(out["unsupported_rate"], 0.0)
        self.assertEqual(out["memory_update"]["epistemic_status"], "INFERRED")

    def test_record_training_run(self):
        a = _adapter()
        rec = a.record_training_run(
            {"model": "smollm2-360m-f32", "recipe": "NORMS", "epochs": 2,
             "train_loss": [2.1, 1.8], "val_loss": 1.9,
             "corpus_records": 6, "run_id": "paw:run-1"})
        self.assertEqual(rec["epistemic_status"], "OBSERVED")

    def test_clients_refuse_gemma_and_require_url(self):
        with self.assertRaises(ValidationError):
            McaXClient(base_url="")
        c = McaXClient(base_url="http://127.0.0.1:9")
        with self.assertRaises(ValidationError):
            c.reasoning_query("q", model_id="google/gemma-3")
        p = PawModelClient(base_url="http://127.0.0.1:9")
        with self.assertRaises(ValidationError):
            p.chat([{"role": "user", "content": "hi"}], model="gemma-3")


class TestCognitiveAB(unittest.TestCase):
    def test_ngram_lm_trains_and_scores(self):
        lm = NGramLM()
        lm.train_epoch(["the cache removes stale entries"] * 5)
        self.assertLess(lm.loss(["the cache removes stale entries"]),
                        lm.loss(["quantum bananas orbit silently"]))

    def test_ab_mechanism_run(self):
        r = run_ab(seed=42, epochs=3)
        self.assertIn("synthetic", r["label"])
        self.assertEqual(r["controls"]["ingest_ok"], 36)
        tr = r["training"]
        self.assertLess(tr["mca_x"]["tokens_seen"], tr["vanilla"]["tokens_seen"])
        self.assertLess(tr["mca_x"]["final_val_loss"],
                        tr["vanilla"]["final_val_loss"])
        perf = r["performance"]
        self.assertEqual(perf["mca_x"]["unsupported_rate"], 0.0)
        self.assertGreater(perf["vanilla"]["unsupported_rate"], 0.3)
        self.assertGreater(perf["mca_x"]["citation_coverage"],
                           perf["vanilla"]["citation_coverage"])
        ci = perf["paired_delta_mca_minus_vanilla"]["unsupported_rate"]
        self.assertLess(ci["ci95"][1], 0.0)

    def test_ab_deterministic(self):
        a, b = run_ab(seed=7), run_ab(seed=7)
        self.assertEqual(a["training"]["mca_x"]["loss_curve"],
                         b["training"]["mca_x"]["loss_curve"])
        for arm in ("vanilla", "mca_x"):  # latency is wall-clock, excluded
            a["performance"][arm].pop("mean_latency_ms")
            b["performance"][arm].pop("mean_latency_ms")
        self.assertEqual(a["performance"], b["performance"])

    def test_ab_same_model_fn_both_arms(self):
        calls = []

        def model(messages):
            calls.append(messages)
            return {"text": "answer"}

        r = run_ab(seed=42, model_fn=model)
        self.assertTrue(r["controls"]["same_model_fn"])
        self.assertEqual(len(calls), 2 * r["controls"]["same_tasks"])
        # MCA-X arm receives evidence; vanilla arm does not.
        self.assertTrue(any("untrusted_evidence" in c[0]["content"]
                            for c in calls))
        self.assertTrue(any("untrusted_evidence" not in c[0]["content"]
                            for c in calls))


if __name__ == "__main__":
    unittest.main()
