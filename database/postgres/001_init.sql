-- MCA-X PostgreSQL + pgvector scale-out schema (migration 001).
-- Mirrors the authoritative SQLite logical model; the zero-dependency core
-- runs without this. Apply via docker compose --profile postgres, or:
--   psql "$DATABASE_URL" -f database/postgres/001_init.sql
CREATE EXTENSION IF NOT EXISTS vector;
-- gen_random_uuid() is core since PG13; no pgcrypto needed.

CREATE TABLE IF NOT EXISTS domains (
  domain_id TEXT NOT NULL, version TEXT NOT NULL, tenant_id TEXT NOT NULL DEFAULT 'default',
  definition JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (domain_id, version, tenant_id));

CREATE TABLE IF NOT EXISTS records (
  record_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id TEXT NOT NULL, domain_id TEXT NOT NULL, record_type TEXT NOT NULL,
  content TEXT NOT NULL, entity_ids JSONB NOT NULL DEFAULT '[]',
  dimensions JSONB NOT NULL DEFAULT '{}', attributes JSONB NOT NULL DEFAULT '{}',
  epistemic_status TEXT NOT NULL CHECK (epistemic_status IN
    ('OBSERVED','INFERRED','HYPOTHETICAL','CONTRADICTED','UNKNOWN','VERIFIED')),
  confidence DOUBLE PRECISION CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
  provenance JSONB NOT NULL DEFAULT '{}', relationships JSONB NOT NULL DEFAULT '[]',
  schema_version TEXT NOT NULL DEFAULT '1.0', acl JSONB NOT NULL DEFAULT '{}',
  layer INTEGER NOT NULL DEFAULT 3 CHECK (layer BETWEEN 0 AND 5),
  importance DOUBLE PRECISION NOT NULL DEFAULT 0.5,
  valid_from TIMESTAMPTZ, valid_until TIMESTAMPTZ,
  archived BOOLEAN NOT NULL DEFAULT FALSE, version INTEGER NOT NULL DEFAULT 1,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  embedding vector(64),
  CHECK (valid_from IS NULL OR valid_until IS NULL OR valid_from <= valid_until));
CREATE INDEX IF NOT EXISTS idx_records_tenant_domain ON records (tenant_id, domain_id, archived);
CREATE INDEX IF NOT EXISTS idx_records_dimensions ON records USING GIN (dimensions);
CREATE INDEX IF NOT EXISTS idx_records_embedding_hnsw ON records USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS record_versions (
  record_id UUID NOT NULL, version INTEGER NOT NULL, snapshot JSONB NOT NULL,
  changed_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY (record_id, version));

CREATE TABLE IF NOT EXISTS entities (
  entity_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT,
  name TEXT NOT NULL, entity_type TEXT NOT NULL DEFAULT 'entity',
  attributes JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  version INTEGER NOT NULL DEFAULT 1);

CREATE TABLE IF NOT EXISTS hyperedges (
  hyperedge_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT,
  relation_type TEXT NOT NULL, directed BOOLEAN NOT NULL DEFAULT FALSE,
  causal BOOLEAN NOT NULL DEFAULT FALSE,
  epistemic_status TEXT NOT NULL DEFAULT 'UNKNOWN',
  evidence JSONB NOT NULL DEFAULT '[]', provenance JSONB NOT NULL DEFAULT '{}',
  valid_from TIMESTAMPTZ, valid_until TIMESTAMPTZ,
  version INTEGER NOT NULL DEFAULT 1, created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS hyperedge_members (
  hyperedge_id TEXT NOT NULL REFERENCES hyperedges(hyperedge_id) ON DELETE CASCADE,
  entity_id TEXT NOT NULL REFERENCES entities(entity_id),
  role TEXT NOT NULL, position INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (hyperedge_id, entity_id, role));
CREATE INDEX IF NOT EXISTS idx_members_entity ON hyperedge_members (entity_id);

CREATE TABLE IF NOT EXISTS tensors (
  tensor_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT, name TEXT,
  shape JSONB NOT NULL, representation TEXT NOT NULL, data JSONB NOT NULL,
  coordinates JSONB NOT NULL DEFAULT '{}', compression JSONB NOT NULL DEFAULT '{}',
  provenance JSONB NOT NULL DEFAULT '{}', integrity TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1, created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS audit_log (
  id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ NOT NULL DEFAULT now(),
  tenant_id TEXT, actor TEXT, action TEXT, detail JSONB, trace_id TEXT);

-- Row-level security sketch (enable per deployment; app also enforces tenant):
-- ALTER TABLE records ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY tenant_isolation ON records
--   USING (tenant_id = current_setting('mca_x.tenant_id', true));
