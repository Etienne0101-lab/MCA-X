# MCA-X Security

- **Authentication:** API keys from `MCA_X_API_KEYS="key:role:tenant,..."`;
  only SHA-256 hashes are retained in memory. `X-API-Key` or
  `Authorization: Bearer`. **Fail-closed:** with no keys configured the
  server refuses to start; auth is disabled only by explicit
  `MCA_X_DEV_MODE=1` (local dev/tests), loudly logged and reported by
  `/health` + `/ready`. Keys must be ≥12 chars; roles/tenants validated
  at startup.
- **Authorization:** RBAC reader < writer < admin. Deletes, export and
  audit require admin; writes require writer. Tool calls pass separate
  authorization + JSON-Schema validation (`constraints.TOOL_REGISTRY`).
- **Tenant isolation:** every record/entity/hyperedge/tensor/trace query is
  tenant-scoped; cross-tenant reads return not-found. Seeded domain
  definitions are shared read-only fallback; tenant domains override.
- **Secrets:** env-only, never hardcoded, logged, or returned. `.env` is
  gitignored; `.env.example` carries placeholders only. Rotate keys by
  updating env and restarting.
- **Rate limiting:** per source, `MCA_X_RATE_LIMIT_PER_MIN`
  (default 240). **Request limits:** `MCA_X_MAX_BODY_BYTES` (413),
  socket timeout, CORS allowlist (`MCA_X_CORS_ORIGINS`, empty = none),
  security headers (nosniff, frame-deny, no-referrer, no-store, CSP).
  **Tracing:** `X-Trace-Id` on every response; audit log for writes
  (`GET /api/v1/audit`, admin); structured JSON logs.
- **Untrusted retrieved content:** memory records are fenced as
  `<untrusted_evidence>` in prompts with an explicit instruction to treat
  them as data. There is no path from retrieved text to tool execution;
  model-generated code is never executed (math via AST whitelist only).
- **Input validation:** strict schemas, per-domain validators reject
  invalid states pre-commit, body must be valid JSON.
- **Transport/storage:** TLS terminates at the reverse proxy (compose
  profile exposes only the API port; Postgres publishes no host port).
  Encryption at rest = host/volume encryption; back up encrypted, off-host
  (`scripts/backup.sh`). Data deletion (`DELETE /memory/records/{id}`,
  admin) and export (`GET /memory/export`, admin) are first-class.
- **Dependencies:** zero runtime dependencies — minimal supply-chain
  surface. Optional profiles (Postgres/pgvector, GPU inference image)
  should be pinned and scanned by the operator.
- **Model policy:** Gemma models hard-excluded at the router (tested).
- Report vulnerabilities privately to the maintainer; do not open public
  issues with exploit details.

## Deployment security checklist (v0.12.0)

- [ ] Fail-closed auth: `MCA_X_API_KEYS` set, placeholder replaced,
      `MCA_X_DEV_MODE` absent in production (deploy preflight enforces).
- [ ] Key rotation: generate new key (`create-key`), add alongside
      old in `MCA_X_API_KEYS`, restart, verify, remove old, restart.
      Roles reader/writer/admin scoped per tenant.
- [ ] Secrets in host `.env` only (gitignored), never chat/repo/logs;
      provider keys (`NVIDIA_API_KEY`, `MINIMAX_API_KEY`,
      embedding key) entered on host by operator.
- [ ] TLS: Caddy automatic HTTPS with DNS pointing at host; plain
      HTTP (`:80`) only on private networks. App/Postgres publish
      no host ports; only Caddy 80/443.
- [ ] Tenant isolation: API keys bind tenant; memory, fabric
      objects, and immune dictionaries are tenant-scoped — another
      tenant's dictionary is invisible; dictionary mismatch/missing
      is a clear refusal, never silent wrong decode. Dictionary
      content is data, never instructions.
- [ ] Rate limits/body/timeout: `MCA_X_RATE_LIMIT_PER_MIN` (240),
      `MCA_X_MAX_BODY_BYTES` (1 MB), request timeout; CORS allowlist
      empty by default; security headers on responses.
- [ ] Container: non-root user, read-only FS, no-new-privileges,
      resource limits, log rotation; native accelerator built in
      image, no binaries committed to repo.
- [ ] Encryption at rest optional: `MXMF_ENCRYPT=1` +
      `MXMF_ENCRYPTION_KEY` (Fernet, fail-closed); back the key up
      in a secret manager — losing it loses encrypted segments.
- [ ] Backups encrypted + off-host, restores tested; audit log and
      Prometheus integrity-failure alert monitored.
