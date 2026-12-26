-- MCA-X migration 002 (v0.3.0): metadata-carrying vectors.
-- Every embedding row carries the full epistemic/temporal/provenance
-- MetadataEnvelope (JSONB) plus denormalized filter columns, mirroring
-- the SQLite embeddings table. Apply after 001_init.sql; the migration
-- runner (mca_x.pgstore.apply_migrations) applies both in order and
-- records them in schema_migrations. Idempotent where Postgres allows.
CREATE EXTENSION IF NOT EXISTS vector;
-- gen_random_uuid() is core since PG13; no pgcrypto needed.

-- Record IDs are operator/ingest-deterministic text IDs, not only UUIDs.
ALTER TABLE records ALTER COLUMN record_id TYPE TEXT USING record_id::text;
ALTER TABLE record_versions ALTER COLUMN record_id TYPE TEXT USING record_id::text;
ALTER TABLE records ADD COLUMN IF NOT EXISTS superseded_by TEXT;
ALTER TABLE entities ADD COLUMN IF NOT EXISTS epistemic_status TEXT DEFAULT 'UNKNOWN';
ALTER TABLE entities ADD COLUMN IF NOT EXISTS provenance JSONB DEFAULT '{}';
ALTER TABLE entities ADD COLUMN IF NOT EXISTS valid_from TIMESTAMPTZ;
ALTER TABLE entities ADD COLUMN IF NOT EXISTS valid_until TIMESTAMPTZ;
ALTER TABLE tensors ADD COLUMN IF NOT EXISTS metadata JSONB;

CREATE TABLE IF NOT EXISTS embeddings (
  record_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  space_id TEXT NOT NULL,
  geometry TEXT,
  model TEXT,
  space_version TEXT,
  dim INTEGER,
  -- pgvector column for the 64-dim built-in spaces (HNSW-indexed).
  -- Trained-model vectors of other dims live in vector_json and are
  -- scored in-process until the operator adds a dimensioned column/index
  -- for that space (see docs/DEPLOYMENT.md).
  embedding vector(64),
  vector_json JSONB NOT NULL,
  metadata JSONB NOT NULL,          -- full MetadataEnvelope
  metadata_hash TEXT NOT NULL,
  domain_id TEXT,
  epistemic_status TEXT CHECK (epistemic_status IN
    ('OBSERVED','INFERRED','HYPOTHETICAL','CONTRADICTED','UNKNOWN','VERIFIED')),
  valid_from TIMESTAMPTZ,
  valid_until TIMESTAMPTZ,
  source_id TEXT,
  archived BOOLEAN NOT NULL DEFAULT FALSE,
  content_hash TEXT,
  record_version INTEGER,
  stale BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (record_id, space_id));
CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
  ON embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_embeddings_filter
  ON embeddings (tenant_id, space_id, domain_id, epistemic_status, archived, stale);
CREATE INDEX IF NOT EXISTS idx_embeddings_temporal
  ON embeddings (tenant_id, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_embeddings_source
  ON embeddings (tenant_id, source_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_metadata_gin
  ON embeddings USING GIN (metadata);

CREATE TABLE IF NOT EXISTS routing_examples (
  id BIGSERIAL PRIMARY KEY, tenant_id TEXT, query TEXT, domain_id TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS retrieval_traces (
  trace_id TEXT PRIMARY KEY, tenant_id TEXT, query TEXT, trace JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
