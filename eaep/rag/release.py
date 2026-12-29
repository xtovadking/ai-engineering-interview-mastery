from dataclasses import dataclass
from hashlib import sha256
import json
from eaep.retrieval.documents import Document

@dataclass(frozen=True)
class AuthorizedScope:
    tenant_id: str
    ticket_id: str
    document_ids: frozenset[str]


@dataclass(frozen=True)
class KnowledgeRelease:
    release_id: str
    model_id: str
    document_json: tuple[str, ...]

    @classmethod
    def publish(cls, documents, active_revisions, model_id):
        # active_revisions is trusted publication metadata, never a request field.
        versions = {}
        for doc in documents:
            key = (doc.tenant_id, doc.document_id, doc.revision)
            if key in versions:
                raise ValueError("Duplicate document revision")
            versions[key] = doc
        snapshot = []
        for (tenant, doc_id), revision in sorted(active_revisions.items()):
            key = (tenant, doc_id, revision)
            if key not in versions:
                raise ValueError("Missing active revision")
            snapshot.append(versions[key].model_dump_json())
        identity = json.dumps({
            "model_id": model_id, "chunking": "words30-overlap5-v1",
            "documents": snapshot
        }, separators=(",", ":"), ensure_ascii=False)
        return cls(sha256(identity.encode()).hexdigest(), model_id, tuple(snapshot))

    def authorized_documents(self, scope):
        docs = [Document.model_validate_json(raw) for raw in self.document_json]
        return [
            d for d in docs if d.tenant_id == scope.tenant_id
            and d.document_id in scope.document_ids
        ]
