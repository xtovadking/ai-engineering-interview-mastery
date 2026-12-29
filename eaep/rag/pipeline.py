"""Local EAEP reference; trusted authorization and publication are prerequisites."""
from dataclasses import dataclass
from hashlib import sha256
import json
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict

from eaep.contracts import TicketInput
from eaep.generation.contracts import Evidence
from eaep.generation.service import GovernedResponse, generate_support
from eaep.retrieval.documents import Document
from eaep.retrieval.hybrid import HybridRetriever


from eaep.rag.release import AuthorizedScope, KnowledgeRelease

class RetrievalAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    release_id: str
    model_id: str
    status: Literal["retrieved", "no_evidence", "unavailable", "closed_ticket"]
    candidate_ids: list[str]
    context_ids: list[str]
    elapsed_ms: float


class RAGResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation: GovernedResponse
    retrieval: RetrievalAudit


def run_rag(ticket: TicketInput, scope: AuthorizedScope, release: KnowledgeRelease,
            embedder, routes, *, verify_draft, deadline_seconds=15,
            top_k=3, max_input_bytes=1800):
    if ticket.tenant_id != scope.tenant_id or ticket.ticket_id != scope.ticket_id:
        raise PermissionError("Ticket outside authorized scope")
    if not 1 <= top_k <= 10 or deadline_seconds <= 0:
        raise ValueError("Invalid retrieval limit or deadline")
    started = monotonic()
    candidates = []
    evidence = []
    status = "closed_ticket" if ticket.status == "closed" else "no_evidence"

    if ticket.status != "closed":
        try:
            if embedder.model_id != release.model_id:
                raise ValueError("Embedding release mismatch")
            docs = release.authorized_documents(scope)
            retriever = HybridRetriever(scope.tenant_id, scope.document_ids,
                                        docs, embedder)
            candidates = retriever.rank(ticket.text, candidate_k=10)["hybrid"]
            # Deliberately use fusion, not the lower-performing fixture reranker.
            evidence = [
                Evidence(tenant_id=chunk.tenant_id, evidence_id=chunk.chunk_id,
                         text=chunk.text)
                for cid in candidates[:top_k]
                for chunk in [retriever.chunks[cid]]
            ]
            if monotonic() - started >= deadline_seconds:
                raise TimeoutError("Retrieval deadline exceeded")
            status = "retrieved" if evidence else "no_evidence"
        except (ValueError, RuntimeError, TimeoutError, OSError):
            status = "unavailable"
            candidates, evidence = [], []

    elapsed = monotonic() - started
    if evidence and elapsed >= deadline_seconds:
        status, candidates, evidence = "unavailable", [], []
    # No provider calls when evidence is empty. A retrieval failure is distinct
    # from a genuine zero-hit search in the retrieval audit.
    generation = generate_support(
        ticket, scope.tenant_id, evidence, routes, verify_draft=verify_draft,
        deadline_seconds=max(0.001, deadline_seconds - elapsed),
        max_input_bytes=max_input_bytes
    )
    return RAGResult(generation=generation, retrieval=RetrievalAudit(
        release_id=release.release_id, model_id=release.model_id,
        status=status, candidate_ids=candidates,
        context_ids=generation.audit.evidence_ids, elapsed_ms=elapsed * 1000
    ))
