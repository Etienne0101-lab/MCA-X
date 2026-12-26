-- MCA-X migration 005 (v0.11.0): MXMF immune-memory dictionary.
-- Additive; rollback: DROP TABLE mxmf_dictionary_entries,
-- mxmf_dictionaries; (fabric rollback() does this and clears the
-- 003/005 schema_migrations rows so migrations can re-apply).
-- Tenant-isolated: every row carries tenant_id and all fabric
-- queries are tenant-scoped; dictionaries are never shared across
-- tenants. Dictionary content is data, never instructions.
CREATE TABLE IF NOT EXISTS mxmf_dictionaries (
  tenant_id TEXT NOT NULL, dictionary_id TEXT NOT NULL,
  version INTEGER NOT NULL, content_hash TEXT, size INTEGER,
  blob BYTEA, fitness_bits_saved DOUBLE PRECISION DEFAULT 0,
  metadata TEXT, created_at TEXT,
  PRIMARY KEY (tenant_id, dictionary_id, version));
CREATE TABLE IF NOT EXISTS mxmf_dictionary_entries (
  tenant_id TEXT NOT NULL, dictionary_id TEXT NOT NULL,
  version INTEGER NOT NULL, entry_id TEXT NOT NULL,
  substring_hash TEXT, length INTEGER, occurrences INTEGER,
  fitness_bits_saved DOUBLE PRECISION DEFAULT 0,
  source_object_ids TEXT, epistemic_statuses TEXT, created_at TEXT,
  PRIMARY KEY (tenant_id, dictionary_id, version, entry_id));
CREATE INDEX IF NOT EXISTS idx_mxmf_dict_tenant
  ON mxmf_dictionaries(tenant_id, version DESC);
