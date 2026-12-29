"""PostgreSQL 17 + pgvector adapter. Use a restricted service role and an idle,
autocommit connection per request; do not nest the request transaction."""
from eaep.retrieval.embed import normalize_rows
from eaep.retrieval.minilm import MODEL, REVISION, MAX_TOKENS

MODEL_ID = f"{MODEL}@{REVISION}:mean:l2:tokens{MAX_TOKENS}"

DENSE_SQL = """
SELECT chunk_id, text, embedding <=> %s::vector AS distance
FROM eaep_knowledge_chunks
WHERE tenant_id = %s AND (document_id, revision, source_sha256) IN (SELECT * FROM unnest(%s::text[], %s::text[], %s::text[]))
ORDER BY distance
LIMIT %s
"""
LEXICAL_SQL = """
SELECT chunk_id, text,
       ts_rank_cd(search_terms, websearch_to_tsquery('english', %s)) AS score
FROM eaep_knowledge_chunks
WHERE tenant_id = %s AND (document_id, revision, source_sha256) IN (SELECT * FROM unnest(%s::text[], %s::text[], %s::text[]))
  AND search_terms @@ websearch_to_tsquery('english', %s)
ORDER BY score DESC, chunk_id
LIMIT %s
"""
INSERT_SQL = """
INSERT INTO eaep_knowledge_chunks
(tenant_id, document_id, revision, chunk_id, word_start, word_end, text,
 source_sha256, text_sha256, embedding_model_id, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (tenant_id, chunk_id) DO NOTHING
RETURNING chunk_id
"""


def vector_literal(vector):
    values = normalize_rows([vector])
    if values.shape != (1, 384):
        raise ValueError("Expected a 384-dimensional MiniLM embedding")
    return "[" + ",".join(str(float(v)) for v in values[0]) + "]"


def upsert_chunks(conn, tenant_id, chunks, vectors, model_id):
    if model_id != MODEL_ID or len(chunks) != len(vectors):
        raise ValueError("Model identity or vector count mismatch")
    if any(c.tenant_id != tenant_id for c in chunks):
        raise PermissionError("Tenant mismatch")
    from hashlib import sha256
    if any(sha256(c.text.encode()).hexdigest()!=c.text_sha256 for c in chunks):raise ValueError("Invalid chunk hash")
    with conn.transaction():
        conn.execute("SELECT set_config('eaep.tenant_id', %s, true)", (tenant_id,))
        for c, v in zip(chunks, vectors):
            values = (c.tenant_id, c.document_id, c.revision, c.chunk_id,
                      c.word_start, c.word_end, c.text, c.source_sha256,
                      c.text_sha256, model_id, vector_literal(v))
            inserted = conn.execute(INSERT_SQL, values).fetchone()
            if inserted is None:
                # Identical immutable replay only; compare vector too.
                existing = conn.execute("""
                    SELECT 1 FROM eaep_knowledge_chunks
                    WHERE tenant_id=%s AND chunk_id=%s AND document_id=%s
                      AND revision=%s AND word_start=%s AND word_end=%s
                      AND text=%s AND source_sha256=%s AND text_sha256=%s
                      AND embedding_model_id=%s AND embedding=%s::vector
                    """, (c.tenant_id,c.chunk_id,c.document_id,c.revision,
                          c.word_start,c.word_end,c.text,c.source_sha256,
                          c.text_sha256,model_id,values[-1])).fetchone()
                if existing is None:
                    raise ValueError("Conflicting immutable chunk")


def search_candidates(conn, scope, release, query, query_vector, model_id, k=10):
    """Scope/release must be from trusted authorization/publication, not a request."""
    from hashlib import sha256
    if type(k) is not int or not 1 <= k <= 100 or model_id != MODEL_ID or release.model_id != model_id:
        raise ValueError("Invalid limit or embedding model")
    docs = release.authorized_documents(scope)
    if not docs or not query.strip():
        return [], []
    ids, revisions, hashes = zip(*[(d.document_id,d.revision,sha256(d.text.encode()).hexdigest()) for d in docs])
    args = (scope.tenant_id,list(ids),list(revisions),list(hashes))
    vector = vector_literal(query_vector)
    with conn.transaction():
        conn.execute("SELECT set_config('eaep.tenant_id', %s, true)", (scope.tenant_id,))
        conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
        dense = conn.execute(DENSE_SQL, (vector,*args,k)).fetchall()
        lexical = conn.execute(LEXICAL_SQL, (query,*args,query,k)).fetchall()
    return dense, lexical
