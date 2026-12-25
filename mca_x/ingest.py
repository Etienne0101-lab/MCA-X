"""Real ingestion pipeline (v0.3.0): files, directories, URLs -> chunked,
provenance-carrying memory records.

Formats: txt / md / html / json / csv in the zero-dependency core; PDF via
the optional `pypdf` extra (pip install 'mca-x[pdf]'). Every chunk record
carries provenance {source_id, source_type, source_uri, retrieved_at} and
attributes {document_hash, chunk_hash, chunk_index, chunk_count, title}.
Hash dedup: re-ingesting unchanged content is a no-op. Incremental
re-ingest of changed content supersedes the old chunks temporally
(valid_until set, superseded_by pointing at the replacement, archived) —
envelopes update with the records, derivation appends, nothing is
silently overwritten. Epistemic status is explicit: default OBSERVED with
a source; ingestion NEVER auto-VERIFIES.
"""
from __future__ import annotations
import csv, hashlib, io, json, os, re, urllib.request
from datetime import date
from html.parser import HTMLParser
from .util import ValidationError, now_iso, sha256_hex

SUPPORTED_SUFFIXES = (".txt", ".md", ".markdown", ".html", ".htm", ".json", ".csv", ".pdf")
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 200


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip, self.title, self._in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            self.title += data
        if data.strip():
            self.parts.append(data.strip())


def extract_html(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html or "")
    text = "\n".join(p for p in parser.parts if p.strip())
    return re.sub(r"\n{3,}", "\n\n", text).strip(), parser.title.strip()


def extract_text(raw: bytes, suffix: str, source_uri: str = "") -> tuple[str, str]:
    """(text, title). Raises ValidationError with an actionable message."""
    suffix = suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ValidationError("PDF ingestion needs the optional extra: "
                                  "pip install 'mca-x[pdf]'")
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages).strip(), ""
    text = raw.decode("utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        return extract_html(text)
    if suffix == ".json":
        data = json.loads(text)
        lines = []

        def walk(node, path=""):
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f"{path}.{k}" if path else k)
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, f"{path}[{i}]")
            elif node is not None:
                lines.append(f"{path}: {node}")
        walk(data)
        return "\n".join(lines), ""
    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return "", ""
        header = rows[0]
        lines = []
        for row in rows[1:]:
            lines.append("; ".join(f"{h}={v}" for h, v in zip(header, row)))
        return "\n".join(lines), ""
    if suffix in (".txt", ".md", ".markdown"):
        title = ""
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip(); break
        return text.strip(), title
    raise ValidationError(f"unsupported ingest format '{suffix}' "
                          f"(supported: {', '.join(SUPPORTED_SUFFIXES)})")


def chunk_text(text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS,
               overlap_chars: int = DEFAULT_OVERLAP_CHARS) -> list[str]:
    """Paragraph-aware chunking with overlap; hard-splits long paragraphs."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        while len(para) > chunk_chars:
            head, para = para[:chunk_chars], para[chunk_chars - overlap_chars:]
            if current:
                chunks.append(current); current = ""
            chunks.append(head)
        if current and len(current) + 2 + len(para) > chunk_chars:
            chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = (tail + "\n\n" + para) if tail else para
        else:
            current = (current + "\n\n" + para) if current else para
    if current.strip():
        chunks.append(current)
    return chunks


def _chunk_record_id(tenant, source_uri, index, chunk_hash):
    digest = hashlib.sha256(
        f"{tenant}|{source_uri}|{index}|{chunk_hash}".encode()).hexdigest()
    return "ing_" + digest[:32]


def ingest_text(store, text: str, source_uri: str, source_type: str = "document",
                domain_id: str = "general_knowledge",
                epistemic_status: str = "OBSERVED", tenant: str = "default",
                title: str = "", attributes: dict | None = None,
                chunk_chars: int = DEFAULT_CHUNK_CHARS,
                overlap_chars: int = DEFAULT_OVERLAP_CHARS,
                actor: str = "ingest") -> dict:
    """Ingest one document. Dedup + incremental supersede by source_uri."""
    if epistemic_status == "VERIFIED":
        raise ValidationError("ingestion never auto-verifies: pass OBSERVED/INFERRED/"
                              "HYPOTHETICAL and verify explicitly afterwards")
    doc_hash = sha256_hex(text or "")
    chunks = chunk_text(text, chunk_chars, overlap_chars)
    if not chunks:
        return {"source_uri": source_uri, "document_hash": doc_hash, "chunks": 0,
                "created": [], "superseded": [], "deduped": True}
    existing = [r for r in store.list_records(tenant, include_archived=True)
                if (r.get("attributes") or {}).get("source_uri") == source_uri
                and not r.get("archived")]
    if existing and all((r["attributes"] or {}).get("document_hash") == doc_hash
                        for r in existing):
        return {"source_uri": source_uri, "document_hash": doc_hash,
                "chunks": len(chunks), "created": [], "superseded": [],
                "deduped": True,
                "record_ids": [r["record_id"] for r in existing]}
    retrieved_at = now_iso()
    records = []
    for i, chunk in enumerate(chunks):
        chunk_hash = sha256_hex(chunk)
        records.append({
            "record_id": _chunk_record_id(tenant, source_uri, i, chunk_hash),
            "domain_id": domain_id, "record_type": "document_chunk",
            "content": chunk, "epistemic_status": epistemic_status,
            "confidence": None, "entity_ids": [],
            "provenance": {"source_id": source_uri, "source_type": source_type,
                           "source_uri": source_uri, "retrieved_at": retrieved_at,
                           "derivation": [{"event": "ingest", "document_hash": doc_hash,
                                           "chunk_index": i, "at": retrieved_at}]},
            "attributes": {**(attributes or {}), "source_uri": source_uri,
                           "document_hash": doc_hash, "chunk_hash": chunk_hash,
                           "chunk_index": i, "chunk_count": len(chunks),
                           "title": title},
            "layer": 3, "importance": 0.5,
        })
    # batch-embed with the real provider when configured (one call, not N)
    _attach_provider_embeddings(records)
    created = []
    for rec in records:
        created.append(store.create_record(rec, tenant=tenant, actor=actor)["record_id"])
    superseded = []
    new_ids = set(created)
    for old in existing:
        if old["record_id"] in new_ids:
            continue
        idx = (old["attributes"] or {}).get("chunk_index", 0)
        replacement = created[min(idx, len(created) - 1)] if created else None
        prov = dict(old.get("provenance") or {})
        prov["derivation"] = list(prov.get("derivation") or []) + [
            {"event": "superseded_by_reingest", "superseded_by": replacement,
             "document_hash": doc_hash, "at": retrieved_at}]
        store.update_record(old["record_id"], {
            "valid_until": date.today().isoformat(),
            "superseded_by": replacement, "archived": True, "provenance": prov,
        }, tenant=tenant, actor=actor)
        superseded.append(old["record_id"])
    return {"source_uri": source_uri, "document_hash": doc_hash,
            "chunks": len(chunks), "created": created, "record_ids": created,
            "superseded": superseded, "deduped": False, "title": title}


def _attach_provider_embeddings(records: list[dict]) -> None:
    """If a real embedding provider is configured, batch-embed chunks and
    attach envelope-wrapped vectors; create_record stores them verbatim.
    Failure leaves the hashing fallback in place (surfaced by /ready)."""
    try:
        from . import embeddings as emb
        adapter = emb.embedding_adapter_from_env()
        if adapter is None:
            return
        items = adapter.embed_texts([r["content"] for r in records], records)
        for rec, item in zip(records, items):
            rec["embeddings"] = [item]
    except Exception:
        return


def ingest_path(store, path: str, domain_id: str = "general_knowledge",
                epistemic_status: str = "OBSERVED", tenant: str = "default",
                recursive: bool = True, actor: str = "ingest") -> dict:
    if os.path.isdir(path):
        files = []
        for root, _dirs, names in os.walk(path):
            for name in sorted(names):
                if os.path.splitext(name)[1].lower() in SUPPORTED_SUFFIXES:
                    files.append(os.path.join(root, name))
            if not recursive:
                break
        results = [ingest_path(store, f, domain_id, epistemic_status, tenant,
                               recursive, actor) for f in sorted(files)]
        return {"path": path, "files": len(files),
                "chunks_created": sum(len(r["created"]) for r in results),
                "superseded": sum(len(r["superseded"]) for r in results),
                "deduped_files": sum(1 for r in results if r["deduped"]),
                "results": results}
    if not os.path.exists(path):
        raise ValidationError(f"ingest path not found: {path}")
    suffix = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        raw = f.read()
    text, title = extract_text(raw, suffix, path)
    return ingest_text(store, text, source_uri=os.path.abspath(path),
                       source_type="file", domain_id=domain_id,
                       epistemic_status=epistemic_status, tenant=tenant,
                       title=title or os.path.basename(path), actor=actor)


def ingest_url(store, url: str, domain_id: str = "general_knowledge",
               epistemic_status: str = "OBSERVED", tenant: str = "default",
               timeout: int = 20, actor: str = "ingest", fetcher=None) -> dict:
    """Fetch a real URL; provenance records source_uri + fetched_at +
    document content_hash (in attributes/provenance derivation)."""
    if not url.lower().startswith(("http://", "https://")):
        raise ValidationError("ingest url must be http(s)")
    if fetcher is not None:
        raw, content_type = fetcher(url)
    else:
        req = urllib.request.Request(
            url, headers={"User-Agent": "MCA-X-ingest/0.3 (+https://github.com/Etienne0101-lab/MCA-X)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(5_000_000)
            content_type = resp.headers.get_content_type()
    suffix = ".html" if "html" in (content_type or "") else \
        os.path.splitext(url.split("?")[0])[1].lower() or ".txt"
    if suffix not in SUPPORTED_SUFFIXES:
        suffix = ".txt"
    text, title = extract_text(raw, suffix, url)
    result = ingest_text(store, text, source_uri=url, source_type="url",
                         domain_id=domain_id, epistemic_status=epistemic_status,
                         tenant=tenant, title=title, actor=actor)
    result["fetched_at"] = now_iso()
    result["content_type"] = content_type
    return result
