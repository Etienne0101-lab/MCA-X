# MCA-X Android Edge

Target reference: Samsung Galaxy S24 FE — Exynos 2400e, ARM64, 8 GB RAM.
Always runtime-detect actual hardware; 8 GB device RAM is not 8 GB
available to a model.

## What runs on device (this release)
`mca_x/edge.py` — `EdgeClient`: local SQLite memory (same typed records,
validators, epistemic statuses), offline domain-gated retrieval, local
validation, capability reporting, and sync of local records to the backend
API (`POST /api/v1/memory/records`) when online. Offline, records are
retained locally and sync reports `offline … retained locally` — graceful
degradation, no data loss. The zero-dependency core is the enabler: it runs
under Termux/Pydroid-style Python or embedded in an app shell without a
native build.

```python
from mca_x.edge import EdgeClient
edge = EdgeClient("mca_x_edge.db", backend_url="https://your-backend", api_key="...")
edge.remember({"domain_id": "general_knowledge", "content": "...",
               "provenance": {"source_id": "field-note"}})
print(edge.recall("...")["results"])
print(edge.sync())   # queued count when offline
```

## Local inference path (documented, not bundled)
llama.cpp builds for Android ARM64 with KleidiAI CPU optimization; run a
small quantized model server on-device and point `LLAMACPP_BASE_URL` at it
— the inference gateway treats it identically to a cloud provider. No
model is bundled in this release and no on-device generation is claimed
until measured on the actual S24 FE (tokens/sec, memory, thermals).

## What stays on the backend
The full database at scale (Postgres/pgvector profile), tensor memory,
consolidation over large corpora, and large-model inference. The edge node
is a lightweight intelligence client: capture, recall, validate, sync.
