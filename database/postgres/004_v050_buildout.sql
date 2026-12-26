-- MCA-X migration 004 (v0.5.0 build-out). Additive; rollback notes inline.
-- 1) record_versions.record_id TEXT (operator text IDs; fresh installs
--    already fixed in 002, this repairs databases migrated before v0.5).
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_name='record_versions' AND column_name='record_id'
               AND data_type='uuid') THEN
    ALTER TABLE record_versions ALTER COLUMN record_id TYPE TEXT
      USING record_id::text;
  END IF;
END $$;
-- 2) MXMF manifest denormalized columns + entity index (existing DBs;
--    fresh installs get them from 003). Backfill runs in fabric init.
ALTER TABLE mxmf_objects ADD COLUMN IF NOT EXISTS epistemic_status TEXT;
ALTER TABLE mxmf_objects ADD COLUMN IF NOT EXISTS valid_from TIMESTAMPTZ;
ALTER TABLE mxmf_objects ADD COLUMN IF NOT EXISTS valid_until TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_mxmf_epistemic_pg ON mxmf_objects(tenant_id, epistemic_status, memory_type);
CREATE INDEX IF NOT EXISTS idx_mxmf_temporal_pg ON mxmf_objects(tenant_id, valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_mxmf_priority_pg ON mxmf_objects(tenant_id, priority DESC);
CREATE TABLE IF NOT EXISTS mxmf_object_entities (
  object_id TEXT, tenant_id TEXT, entity_id TEXT,
  PRIMARY KEY (object_id, entity_id));
CREATE INDEX IF NOT EXISTS idx_mxmf_entities_pg ON mxmf_object_entities(tenant_id, entity_id);
-- 3) HDC bindings persistence parity (SQLite: hdc_bindings table).
--    Rollback: DROP TABLE hdc_bindings;
CREATE TABLE IF NOT EXISTS hdc_bindings (
  binding_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, record_id TEXT,
  dim INTEGER NOT NULL, seed INTEGER NOT NULL, role_filler JSONB NOT NULL,
  vector JSONB NOT NULL, metadata JSONB NOT NULL, metadata_hash TEXT,
  created_at TIMESTAMPTZ DEFAULT now());
CREATE INDEX IF NOT EXISTS idx_hdc_tenant ON hdc_bindings(tenant_id, record_id);
-- 4) Routing-example consent flag (learned routing collection is opt-in).
ALTER TABLE routing_examples ADD COLUMN IF NOT EXISTS consent BOOLEAN DEFAULT FALSE;
-- 5) Scale indexes for records/embeddings candidate filtering.
CREATE INDEX IF NOT EXISTS idx_records_epistemic ON records(tenant_id, epistemic_status, archived);
CREATE INDEX IF NOT EXISTS idx_records_temporal ON records(tenant_id, valid_from, valid_until);
