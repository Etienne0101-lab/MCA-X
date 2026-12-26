# MCA-X Milestones M0–M12

Status is honest: "implemented" means working code + passing tests in this
release; it does not mean production-certified (see VERIFICATION.md).

| Milestone | Scope | Acceptance | Status |
|---|---|---|---|
| M0 Audit/baseline | Environment + dependency audit, naive-RAG baseline | DEPENDENCY_AUDIT.md; benchmark baseline runs | ✅ implemented |
| M1 Domain registry | 14 versioned domains, typed schemas, validators | Invalid states rejected pre-commit (tests) | ✅ implemented |
| M2 Persistent memory | Typed records, 6 dimensions, temporal validity, layers, consolidation | Versioning/tenant/contradiction/export tests | ✅ implemented (SQLite; Postgres schema shipped) |
| M3 Hypergraph | N-ary edges, roles, traversal budgets, causal paths | Cycle/budget/temporal tests | ✅ implemented |
| M4 Retrieval/routing | Domain-gated hybrid retrieval, traces | Benchmark + trace tests | ✅ implemented (deterministic router) |
| M5 Constraints/evidence | Schema/math/FSM/rules/tool auth, reconciliation | Rejection + validity-level tests | ✅ implemented |
| M6 Cross-domain | Intersection schemas, adapters, shared entities | Intersection tests | ✅ implemented |
| M7 Hyperbolic + tensor | Poincaré embeddings; experimental tensor memory | Distance/reconstruction tests | ✅ implemented (tensor supported v0.5.0) |
| M8 Inference gateway | Model registry, OpenAI-compat adapters, fallback, policy | Gemma-exclusion + fallback tests; live provider proof needs operator keys | ⚠️ implemented, live-provider unverified |
| M9 Neuro-symbolic binding | HDC/VSA bind/bundle/cleanup + metrics | Capacity/noise tests | ✅ implemented (supported v0.5.0) |
| M10 Learned routing | Example collection, centroid classifier vs baseline; GRPO etc. research-only | Evaluation harness; off by default | ✅ implemented (supported v0.5.0) |
| M11 Hardware/security/reliability | Capability detection, CPU fallback, auth/RBAC/tenants/rate-limit/audit, backup/restore | Auth + API tests; restore script | ⚠️ implemented; load/security audit pending |
| M12 Production deployment | Docker/compose profiles, k8s optional, CI, docs | Compose + CI files; benchmark certification on real corpus | ⚠️ deployment artifacts shipped; certification pending real-corpus benchmark + operator hardening |

Known issues: lexical (hashing) embeddings until a provider is
configured; keyword domain classifier until the routing gate has
consented examples; single-writer SQLite (Postgres profile for scale).
Android app source + GPU profile shipped v0.5.0; APK compile/GPU
execution proofs are CI/host steps. Each is documented in
VERIFICATION.md.
