-- Clean-room PostgreSQL Row-Level Security (RLS) + pgvector 0.8+ HNSW schema
-- Demonstrates multi-tenant isolation enforced at the database layer via session GUC.

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS documents CASCADE;

CREATE TABLE documents (
    id          BIGINT PRIMARY KEY,
    tenant_id   INTEGER NOT NULL,
    topic_id    SMALLINT NOT NULL,
    embedding   vector(384) NOT NULL
);

-- Non-superuser application role with NOBYPASSRLS (required for RLS enforcement;
-- superusers and BYPASSRLS roles bypass RLS even when FORCE ROW LEVEL SECURITY is set).
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'app_user') THEN
        CREATE ROLE app_user LOGIN PASSWORD 'app_user_pass'
            NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    ELSE
        ALTER ROLE app_user WITH LOGIN PASSWORD 'app_user_pass'
            NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO app_user;
GRANT SELECT ON TABLE documents TO app_user;

-- Fail-closed tenant isolation policy:
-- If app.tenant_id is unset or empty, NULLIF(..., '') evaluates to NULL,
-- causing (tenant_id = NULL) -> UNKNOWN -> 0 rows returned (zero leakage).
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON documents;
CREATE POLICY tenant_isolation ON documents
    FOR SELECT
    TO app_user
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::integer);

-- Note: HNSW index is created AFTER bulk COPY load for optimal build speed:
-- CREATE INDEX idx_documents_embedding_hnsw
--     ON documents
--     USING hnsw (embedding vector_cosine_ops)
--     WITH (m = 16, ef_construction = 64);
