# Dependency & Licensing Audit

Founding-release rule: zero hard dependencies (Python 3.11+ stdlib +
SQLite, PSF license). Everything below was evaluated for adoption as an
optional profile/adapter; research implementations are not assumed
production-ready. Licenses are as published by each project at audit time;
re-verify before commercial redistribution.

| Technology | Role | License | Decision |
|---|---|---|---|
| PostgreSQL | Authoritative structured memory at scale | PostgreSQL License (permissive) | **Adopt as optional profile** — schema/migration shipped (`database/postgres/001_init.sql`), compose `postgres` profile |
| pgvector | Vector search in Postgres (HNSW/IVFFlat) | PostgreSQL License | **Adopt in Postgres profile** — `vector(64)` + HNSW cosine index |
| Qdrant | Dedicated hybrid vector search | Apache-2.0 | Defer — only if pgvector benchmarks insufficient; API stays stable |
| TileDB | Multidimensional dense/sparse arrays | MIT | Defer — tensor module is supported stdlib; revisit if tensor workloads outgrow it |
| Zarr | Chunked ND arrays | MIT | Defer — same as TileDB |
| Apache Arrow / Parquet | Columnar interchange/analytics | Apache-2.0 | Defer — export is JSON in founding release; Parquet export is a clean add-on |
| llama.cpp | Local/ARM64 inference, KleidiAI | MIT | **Adopt as adapter** — OpenAI-compatible server via `LLAMACPP_BASE_URL`; Android path documented |
| Mamba / SSM hybrids | Alternative sequence models | Apache-2.0 (research code) | Evaluated, not shipped: plugs in as an OpenAI-compatible provider if an operator runs one; not a memory replacement |
| Outlines | Grammar-constrained decoding | Apache-2.0 | Defer — structured-output validation ships; constrained decoding belongs to the inference server |
| PyTorch / Triton | GPU compute, custom kernels | BSD-3 / MIT | Defer — profile first; no custom kernels until a measured bottleneck justifies them |
| Hyperbolic embedding libs (e.g. geoopt) | Poincaré-ball ops | MIT | Implemented directly (stable distance/projection, tested); adopt lib only if training embeddings |
| HDC/VSA libraries | Hyperdimensional computing | varies | Implemented directly as supported module with measured capacity + persistence |
| Kuzu (embedded graph) | Property graph + Cypher | MIT | Defer — relational hyperedge tables authoritative until benchmarks justify a graph engine |
| FastAPI | API framework | MIT | Defer — stdlib `http.server` keeps zero-install; OpenAPI doc shipped; FastAPI is a drop-in later |
| OpenAI-compatible APIs | Cloud inference | provider terms | **Adopt as adapter** — env keys only; default Nemotron 3.5 Lightning, MiniMax M3.1 Flash fallback; Gemma excluded by policy |

Security note: zero runtime dependencies minimizes supply-chain surface.
Optional profile images (pgvector/pgvector, llama.cpp server) should be
pinned by digest and scanned by the operator.
