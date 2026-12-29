"""Native PostgreSQL RAG adapter; actual MiniLM embeddings, trusted scope/release."""
from eaep.generation.contracts import Evidence
from eaep.generation.service import generate_support
from eaep.retrieval.documents import chunk_document,load_documents
from eaep.retrieval.pg import upsert_chunks,search_candidates
from eaep.retrieval.hybrid import reciprocal_rank_fusion
def seed(conn,embedder):
    docs=load_documents()
    for tenant in sorted({d.tenant_id for d in docs}):
        chunks=[c for doc in docs if doc.tenant_id==tenant for c in chunk_document(doc)]
        upsert_chunks(conn,tenant,chunks,embedder.encode([c.text for c in chunks]),embedder.model_id)
def native_rag(conn,ticket,scope,release,embedder,routes,verify_draft):
    if (ticket.tenant_id,ticket.ticket_id)!=(scope.tenant_id,scope.ticket_id):raise PermissionError("Ticket scope mismatch")
    try:
        dense,lexical=search_candidates(conn,scope,release,ticket.text,embedder.encode([ticket.text])[0],embedder.model_id) if ticket.status!="closed" else ([],[])
    except Exception as exc:
        # Only at the retrieval boundary: fail closed; caller must log sanitized failure.
        return generate_support(ticket,scope.tenant_id,[],routes,verify_draft=verify_draft)
    allowed={c.chunk_id:c for d in release.authorized_documents(scope) for c in chunk_document(d)}
    ranked=reciprocal_rank_fusion([[r[0] for r in dense],[r[0] for r in lexical]]) if ticket.status!="closed" else []
    evidence=[Evidence(tenant_id=scope.tenant_id,evidence_id=cid,text=allowed[cid].text) for cid,_ in ranked[:3] if cid in allowed]
    return generate_support(ticket,scope.tenant_id,evidence,routes,verify_draft=verify_draft)
