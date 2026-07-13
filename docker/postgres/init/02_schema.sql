\set ON_ERROR_STOP on

CREATE TABLE IF NOT EXISTS documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_id BIGINT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT,
    author TEXT,
    published_at DATE,
    source_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT documents_source_unique UNIQUE (source_type, source_id),
    CONSTRAINT documents_source_type_check
        CHECK (source_type IN ('blog', 'hufspress')),
    CONSTRAINT documents_source_id_check CHECK (source_id > 0),
    CONSTRAINT documents_title_check CHECK (btrim(title) <> ''),
    CONSTRAINT documents_content_check CHECK (btrim(content) <> ''),
    CONSTRAINT documents_source_hash_check
        CHECK (source_hash ~ '^[0-9a-f]{64}$')
);

CREATE TABLE IF NOT EXISTS document_topics (
    document_id BIGINT NOT NULL
        REFERENCES documents (id) ON DELETE CASCADE,
    name TEXT NOT NULL,

    PRIMARY KEY (document_id, name),
    CONSTRAINT document_topics_name_check CHECK (btrim(name) <> '')
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL
        REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    heading TEXT,
    section_path TEXT,
    body TEXT,
    search_text_compact TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding vector(1024),
    embedding_model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT document_chunks_position_unique
        UNIQUE (document_id, chunk_index),
    CONSTRAINT document_chunks_index_check CHECK (chunk_index >= 0),
    CONSTRAINT document_chunks_content_check CHECK (btrim(content) <> ''),
    CONSTRAINT document_chunks_heading_check
        CHECK (heading IS NULL OR btrim(heading) <> ''),
    CONSTRAINT document_chunks_section_path_check
        CHECK (section_path IS NULL OR btrim(section_path) <> ''),
    CONSTRAINT document_chunks_body_check
        CHECK (body IS NULL OR btrim(body) <> ''),
    CONSTRAINT document_chunks_search_text_compact_check
        CHECK (btrim(search_text_compact) <> ''),
    CONSTRAINT document_chunks_content_hash_check
        CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    CONSTRAINT document_chunks_embedding_model_check
        CHECK (
            (embedding IS NULL AND embedding_model IS NULL)
            OR (embedding IS NOT NULL AND btrim(embedding_model) <> '')
        )
);

CREATE INDEX IF NOT EXISTS documents_source_type_idx
    ON documents (source_type);

CREATE INDEX IF NOT EXISTS documents_published_at_idx
    ON documents (published_at)
    WHERE published_at IS NOT NULL;

CREATE INDEX IF NOT EXISTS documents_category_idx
    ON documents (category)
    WHERE category IS NOT NULL;

CREATE INDEX IF NOT EXISTS documents_title_content_pgroonga_idx
    ON documents
    USING pgroonga (title, content);

CREATE INDEX IF NOT EXISTS document_topics_name_idx
    ON document_topics (name);

CREATE INDEX IF NOT EXISTS document_chunks_embedding_model_idx
    ON document_chunks (embedding_model)
    WHERE embedding_model IS NOT NULL;

CREATE INDEX IF NOT EXISTS document_chunks_section_path_idx
    ON document_chunks (section_path)
    WHERE section_path IS NOT NULL;

CREATE INDEX IF NOT EXISTS document_chunks_text_pgroonga_idx
    ON document_chunks
    USING pgroonga (content, section_path, heading, body);

CREATE INDEX IF NOT EXISTS document_chunks_compact_pgroonga_idx
    ON document_chunks
    USING pgroonga (search_text_compact);

CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS documents_set_updated_at ON documents;
CREATE TRIGGER documents_set_updated_at
BEFORE UPDATE ON documents
FOR EACH ROW
EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS document_chunks_set_updated_at ON document_chunks;
CREATE TRIGGER document_chunks_set_updated_at
BEFORE UPDATE ON document_chunks
FOR EACH ROW
EXECUTE FUNCTION set_updated_at();
