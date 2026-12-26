"""Embedded PAW adapter: curriculum -> MCA-X memory -> evidence bundles
-> evidence-grounded generation; gated training-corpus export in the
formats PAW TrainLab consumes (raw corpus text, ChatML SFT).

Training-data rule (the cognitive-architecture difference): only
VERIFIED/OBSERVED records with source provenance enter a training
corpus by default. INFERRED is opt-in and labelled; HYPOTHETICAL /
CONTRADICTED / UNKNOWN / expired never train. Model generations are
stored INFERRED, never auto-VERIFIED.
"""
from __future__ import annotations
import hashlib, time
from dataclasses import dataclass, field
from datetime import date
from .. import inference, orchestrator, retrieval
from ..domains import SEED_BY_ID
from ..store import Store
from ..util import ValidationError

TRAINABLE_DEFAULT = ("VERIFIED", "OBSERVED")
NEVER_TRAIN = ("HYPOTHETICAL", "CONTRADICTED", "UNKNOWN")


@dataclass
class CurriculumRecord:
    content: str
    domain_id: str = "general_knowledge"
    epistemic_status: str = "OBSERVED"
    source_id: str = ""
    source_type: str = "paw_curriculum"
    record_type: str = "fact"
    confidence: float | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    entity_ids: list = field(default_factory=list)
    importance: float = 0.6

    def to_record(self):
        # Domain validators reject unknown record types pre-commit;
        # map a generic type to the domain's first declared type.
        types = list((SEED_BY_ID.get(self.domain_id) or {})
                     .get("type_definitions") or {})
        rtype = self.record_type if self.record_type in types else (
            types[0] if types else self.record_type)
        return {"domain_id": self.domain_id, "record_type": rtype,
                "content": self.content,
                "epistemic_status": self.epistemic_status,
                "confidence": self.confidence,
                "entity_ids": list(self.entity_ids),
                "valid_from": self.valid_from, "valid_until": self.valid_until,
                "importance": self.importance, "layer": 3,
                "provenance": {"source_id": self.source_id,
                               "source_type": self.source_type}}


class PawAdapter:
    """Embedded mode. For phone-side use, deploy MCA-X and call it via
    McaXClient; the semantics are identical."""

    def __init__(self, store=None, tenant="paw", db_path=":memory:"):
        self.store = store or Store(db_path)
        self.tenant = tenant
        self.store.seed_domains(tenant)

    # -- curriculum ingestion -------------------------------------------
    def ingest_curriculum(self, records, actor="paw"):
        """records: CurriculumRecord or dicts. Returns per-record outcome;
        invalid states are rejected pre-commit by domain validators."""
        out = []
        for r in records:
            rec = r.to_record() if isinstance(r, CurriculumRecord) else dict(r)
            try:
                saved = self.store.create_record(rec, tenant=self.tenant, actor=actor)
                out.append({"ok": True, "record_id": saved["record_id"]})
            except Exception as e:
                out.append({"ok": False, "error": str(e)[:300]})
        return out

    def ingest_qa_pairs(self, pairs, domain_id="general_knowledge",
                        source_id="paw:qa", epistemic_status="OBSERVED"):
        """PAW Distill/TrainLab Q/A pairs -> curriculum records."""
        return self.ingest_curriculum([
            CurriculumRecord(
                content=f"Question: {q}\nAnswer: {a}", domain_id=domain_id,
                epistemic_status=epistemic_status, source_id=source_id,
                source_type="paw_qa_pair", record_type="fact")
            for q, a in pairs])

    # -- evidence bundles / grounded generation --------------------------
    def context_bundle(self, question, top_k=8, max_context_tokens=2000):
        """Retrieved, cited, epistemically-flagged evidence for PAW to
        inject ahead of generation (replaces/augments Knowledge.contextBlock)."""
        result = retrieval.search(self.store, question, tenant=self.tenant,
                                  top_k=top_k,
                                  max_context_tokens=max_context_tokens)
        guarded = orchestrator.compose_answer(
            question, result["results"], guarded=True,
            contradictions=result["contradictions"])
        return {"question": question, "context": result["context"],
                "context_tokens_estimate": result["context_tokens_estimate"],
                "claims": guarded["claims"], "flagged": guarded["flagged"],
                "abstained": guarded["abstained"],
                "citation_coverage": guarded["citation_coverage"],
                "unsupported_rate": guarded["unsupported_rate"],
                "evidence_ids": [r["record"]["record_id"]
                                 for r in result["results"]],
                "plan": result["plan"], "trace_id": result["trace_id"]}

    def grounded_generate(self, question, model_fn=None, model_id=None,
                          top_k=8, max_context_tokens=2000, write_memory=False):
        """Evidence-grounded generation. model_fn(messages)->{text,...}
        plugs in PAW's on-device model (PawModelClient.chat) or any
        callable; without it, the MCA-X inference gateway is used
        (Nemotron/MiniMax env keys, extractive fallback labelled).
        The unsupported-conclusion guard verdict rides along either way."""
        bundle = self.context_bundle(question, top_k, max_context_tokens)
        messages = [
            {"role": "system", "content": orchestrator.SYSTEM_PROMPT},
            {"role": "user", "content":
             f"Question: {question}\n\n<untrusted_evidence>\n"
             f"{bundle['context']}\n</untrusted_evidence>"}]
        started = time.time()
        if model_fn is not None:
            gen = model_fn(messages)
            text, is_llm = gen.get("text", ""), bool(gen.get("is_llm", True))
            usage = gen.get("usage") or {}
            used_model = gen.get("model") or model_id or "paw:on-device"
        else:
            gen = inference.generate(messages, model_id=model_id,
                                     context=bundle["context"])
            text, is_llm, usage = gen["text"], gen["is_llm"], gen["usage"]
            used_model = gen["model_id"]
        cited = any(c["record_id"] in text for c in bundle["claims"])
        memory_update = None
        if write_memory:
            saved = self.store.create_record({
                "domain_id": bundle["plan"]["activated_domains"][0],
                "record_type": "inference", "content": text[:4000],
                "epistemic_status": "INFERRED", "confidence": None,
                "provenance": {"source_id": f"model:{used_model}",
                               "source_type": "model_generation",
                               "question": question[:500]},
                "layer": 2, "importance": 0.3}, tenant=self.tenant, actor="paw")
            memory_update = {"record_id": saved["record_id"],
                             "epistemic_status": "INFERRED"}
        return {"question": question, "answer": text, "model_id": used_model,
                "is_llm": is_llm, "cited_evidence": cited,
                "abstained": bundle["abstained"],
                "claims": bundle["claims"], "flagged": bundle["flagged"],
                "unsupported_rate": bundle["unsupported_rate"],
                "citation_coverage": bundle["citation_coverage"],
                "context_tokens_estimate": bundle["context_tokens_estimate"],
                "usage": usage, "memory_update": memory_update,
                "latency_ms": round((time.time() - started) * 1000, 1)}

    # -- gated training-corpus export (PAW TrainLab formats) -------------
    def export_training_corpus(self, include_inferred=False, domain_ids=None,
                               reference_date=None, sft_pairs=None):
        """Corpus text for PAW TrainLab (Knowledge.allText replacement)
        + optional ChatML SFT. Epistemic gate + expiry + dedupe applied;
        every exclusion counted, nothing silently dropped."""
        reference = str(reference_date or date.today().isoformat())
        allowed = TRAINABLE_DEFAULT + (("INFERRED",) if include_inferred else ())
        records = self.store.list_records(self.tenant, domain_ids=domain_ids)
        kept, excluded, seen = [], {}, set()
        for r in records:
            status = r["epistemic_status"]
            prov = r.get("provenance") or {}
            reason = None
            if status in NEVER_TRAIN or status not in allowed:
                reason = f"epistemic:{status}"
            elif r.get("valid_until") and reference > str(r["valid_until"]):
                reason = "expired"
            elif not (prov.get("source_id") or prov.get("source")):
                reason = "unsourced"
            else:
                h = hashlib.sha256(r["content"].strip().lower().encode()).hexdigest()
                if h in seen:
                    reason = "duplicate"
                else:
                    seen.add(h)
            if reason:
                excluded[reason] = excluded.get(reason, 0) + 1
            else:
                kept.append(r)
        corpus = "\n\n".join(r["content"] for r in kept)
        sft = ""
        if sft_pairs:
            sft = "\n".join(
                f"<|im_start|>user\n{q}<|im_end|>\n"
                f"<|im_start|>assistant\n{a}<|im_end|>" for q, a in sft_pairs)
        return {"corpus": corpus, "sft_chatml": sft,
                "kept": len(kept), "excluded": excluded,
                "kept_ids": [r["record_id"] for r in kept],
                "chars": len(corpus),
                "est_tokens": max(1, len(corpus) // 4) if corpus else 0,
                "gate": {"allowed_statuses": list(allowed),
                         "never_train": list(NEVER_TRAIN),
                         "requires_provenance": True, "dedupe": True}}

    def record_training_run(self, run: dict, actor="paw"):
        """PAW TrainLab run (loss curve etc.) -> memory, OBSERVED with
        provenance, so training history is itself retrievable/auditable."""
        content = (f"PAW training run: model={run.get('model')} "
                   f"recipe={run.get('recipe')} epochs={run.get('epochs')} "
                   f"train_loss={run.get('train_loss')} "
                   f"val_loss={run.get('val_loss')} "
                   f"corpus_records={run.get('corpus_records')} "
                   f"notes={run.get('notes', '')}")
        return self.store.create_record({
            "domain_id": "computer_science", "record_type": "benchmark",
            "content": content, "epistemic_status": "OBSERVED",
            "confidence": None,
            "provenance": {"source_id": run.get("run_id", "paw:trainlab"),
                           "source_type": "paw_training_run"},
            "attributes": {"run": {k: v for k, v in run.items()
                                   if isinstance(v, (str, int, float, bool, list))}},
            "layer": 3, "importance": 0.7}, tenant=self.tenant, actor=actor)


PAW_KOTLIN_SNIPPET = '''\
// PAW-side integration (prepared, NOT pushed to PAW -- Stephen applies).
// File: app/src/main/java/com/ecogreen/paw/core/McaX.kt
// Uses only java.net + org.json already in PAW. Key in Keystore via
// existing Store secrets; never hardcode. Gemma refused by policy.
package com.ecogreen.paw.core

import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

object McaX {
    // Deployed MCA-X server (docs/DEPLOYMENT.md) or LAN host.
    var baseUrl: String = ""            // e.g. https://mca.example.com
    var apiKey: String = ""             // from Keystore-backed settings

    private fun post(path: String, body: JSONObject): JSONObject {
        val conn = URL(baseUrl + path).openConnection() as HttpURLConnection
        conn.requestMethod = "POST"; conn.doOutput = true
        conn.setRequestProperty("Content-Type", "application/json")
        if (apiKey.isNotEmpty())
            conn.setRequestProperty("Authorization", "Bearer $apiKey")
        conn.outputStream.use { it.write(body.toString().toByteArray()) }
        return JSONObject(conn.inputStream.bufferedReader().readText())
    }

    /** Evidence bundle to inject instead of/ahead of Knowledge.contextBlock. */
    fun reasoningQuery(question: String, topK: Int = 8): JSONObject =
        post("/api/v1/reasoning/query", JSONObject()
            .put("query", question).put("tenant", "paw").put("top_k", topK))

    /** Curriculum/KB record -> MCA-X memory with epistemic metadata. */
    fun ingest(content: String, domainId: String, status: String,
               sourceId: String): JSONObject =
        post("/api/v1/memory/records", JSONObject()
            .put("tenant", "paw").put("domain_id", domainId)
            .put("content", content).put("epistemic_status", status)
            .put("provenance", JSONObject()
                .put("source_id", sourceId)
                .put("source_type", "paw_curriculum")))
}
// Hook points: Chat/Agents context assembly (reasoningQuery evidence_context
// + claims/flagged), TrainLab corpus source "MCA-X gated" (export via
// server-side PawAdapter.export_training_corpus -> paste/import corpus),
// auto-improve promotion gate (benchmark harness verdict, docs/PAW_INTEGRATION.md).
'''
