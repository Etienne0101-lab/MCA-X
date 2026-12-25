-- MXMF Memory Fabric (v0.4.0) Postgres schema.
-- Additive only: canonical MCA-X tables are untouched. Rollback:
-- DROP TABLE mxmf_artifacts, mxmf_predictions, mxmf_counters,
-- mxmf_audit, mxmf_access, mxmf_objects, mxmf_segments;
-- NOTE: the pg fabric backend is the next milestone; v0.4.0 MXMF runs
-- on the SQLite/filesystem segment profile and errors clearly on pg.
CREATE TABLE IF NOT EXISTS mxmf_segments (
  segment_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, codec TEXT NOT NULL,
  codec_version TEXT, profile TEXT, lossy BOOLEAN DEFAULT FALSE,
  params JSONB DEFAULT '{}', raw_len BIGINT, stored_len BIGINT,
  refcount INTEGER DEFAULT 1, encrypted BOOLEAN DEFAULT FALSE,
  location TEXT, blob BYTEA, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS mxmf_objects (
  object_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT,
  memory_type TEXT, record_id TEXT, tier TEXT, fidelity TEXT,
  canonical BOOLEAN DEFAULT TRUE, content_hash TEXT,
  segment_id TEXT REFERENCES mxmf_segments(segment_id),
  priority REAL, metadata JSONB NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now());
CREATE INDEX IF NOT EXISTS idx_mxmf_obj_pg ON mxmf_objects(tenant_id, domain_id, tier);
CREATE INDEX IF NOT EXISTS idx_mxmf_hash_pg ON mxmf_objects(tenant_id, content_hash);
CREATE TABLE IF NOT EXISTS mxmf_access (
  id BIGSERIAL PRIMARY KEY, tenant_id TEXT, object_id TEXT, domain_id TEXT,
  action TEXT, ts TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS mxmf_audit (
  id BIGSERIAL PRIMARY KEY, tenant_id TEXT, actor TEXT, action TEXT,
  detail JSONB, ts TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS mxmf_counters (
  tenant_id TEXT, name TEXT, value DOUBLE PRECISION DEFAULT 0,
  PRIMARY KEY (tenant_id, name));
CREATE TABLE IF NOT EXISTS mxmf_predictions (
  id BIGSERIAL PRIMARY KEY, tenant_id TEXT, context_domain TEXT,
  object_id TEXT, hit BOOLEAN DEFAULT FALSE, ts TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS mxmf_artifacts (
  artifact_id TEXT PRIMARY KEY, tenant_id TEXT, name TEXT, version TEXT,
  base_version TEXT, content_hash TEXT, size BIGINT, manifest JSONB,
  provenance JSONB, licence TEXT, created_at TIMESTAMPTZ DEFAULT now(),
  UNIQUE (tenant_id, name, version));
