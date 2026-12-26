# MCA-X Android Edge

Target reference: Samsung Galaxy S24 FE — Exynos 2400e, ARM64, 8 GB RAM.
Always runtime-detect actual hardware; 8 GB device RAM is not 8 GB
available to a model.

## What runs on device (v0.5.0)
Two clients, same backend contract:

1. **`android/` — real Android app** (Kotlin, framework-only: no
   AndroidX, no third-party dependencies). Local SQLite memory storing
   records with their full metadata envelopes verbatim; offline
   token-overlap search showing epistemic status + provenance per hit;
   sync pushes unsynced records to `POST /api/v1/memory/records` and
   pulls `GET /api/v1/memory/records`; API key encrypted under an
   AndroidKeyStore AES-GCM key (plaintext never on disk); hardware
   detection (model/SoC/ABI/RAM). The debug APK is built by the CI
   `android-build` job (Gradle 8.7, JDK 17) once `ci/mca-x-ci.yml` is
   pasted into `.github/workflows/` — the authoring VM has no Android
   SDK, so APK compile proof comes from CI and on-device proof from
   installing it on the S24 FE. Neither is claimed before it happens.
2. **`mca_x/edge.py` — `EdgeClient`** (Python, desktop/testing/Termux):
   local SQLite memory (same typed records, validators, epistemic
   statuses), offline domain-gated retrieval, local validation,
   capability reporting, and sync of local records + metadata-carrying
   embeddings to the backend API when online. Offline, records are
   retained locally and sync reports `offline … retained locally` —
   graceful degradation, no data loss.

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
