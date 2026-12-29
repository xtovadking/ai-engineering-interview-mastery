BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS eaep_knowledge_chunks (
    tenant_id text NOT NULL,
    document_id text NOT NULL,
    revision text NOT NULL,
    chunk_id text NOT NULL,
    word_start integer NOT NULL CHECK (word_start >= 0),
    word_end integer NOT NULL CHECK (word_end > word_start),
    text text NOT NULL,
    source_sha256 text NOT NULL,
    text_sha256 text NOT NULL,
    embedding_model_id text NOT NULL CHECK (
        embedding_model_id =
        'sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41:mean:l2:tokens256'
    ),
    embedding vector(384) NOT NULL,
    search_terms tsvector GENERATED ALWAYS AS
        (to_tsvector('english'::regconfig, text)) STORED,
    PRIMARY KEY (tenant_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS knowledge_scope_idx
    ON eaep_knowledge_chunks (tenant_id, document_id);
CREATE INDEX IF NOT EXISTS knowledge_terms_idx
    ON eaep_knowledge_chunks USING gin (search_terms);
CREATE INDEX IF NOT EXISTS knowledge_vector_idx
    ON eaep_knowledge_chunks USING hnsw (embedding vector_cosine_ops);

ALTER TABLE eaep_knowledge_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE eaep_knowledge_chunks FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS knowledge_tenant ON eaep_knowledge_chunks;
CREATE POLICY knowledge_tenant ON eaep_knowledge_chunks
    USING (tenant_id = current_setting('eaep.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('eaep.tenant_id', true));
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='eaep_reader') THEN
    CREATE ROLE eaep_reader NOLOGIN NOSUPERUSER NOBYPASSRLS;
  END IF;
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='eaep_ingest') THEN
    CREATE ROLE eaep_ingest NOLOGIN NOSUPERUSER NOBYPASSRLS;
  END IF;
END $$;
GRANT SELECT ON eaep_knowledge_chunks TO eaep_reader, eaep_ingest;
GRANT INSERT ON eaep_knowledge_chunks TO eaep_ingest;
COMMIT;
