from collections import defaultdict
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from eaep.retrieval.documents import chunk_document, load_documents
from eaep.retrieval.faiss_index import TenantFlatIndex
from eaep.retrieval.minilm import MiniLMEmbedder


def reciprocal_rank_fusion(rankings, constant=60):
    if constant < 1:
        raise ValueError("Rank constant must be positive")
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), 1):
            scores[chunk_id] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def rerank(query, fused, chunks):
    """Transparent term-coverage baseline, not a neural cross-encoder."""
    terms = set(re.findall(r"\w+", query.casefold()))
    def key(item):
        chunk_id, score = item
        words = set(re.findall(r"\w+", chunks[chunk_id].text.casefold()))
        coverage = len(terms & words) / max(1, len(terms))
        return (-coverage, -score, chunk_id)
    return [chunk_id for chunk_id, _ in sorted(fused, key=key)]


class HybridRetriever:
    def __init__(self, tenant_id, allowed_document_ids, documents, embedder):
        self.tenant_id = tenant_id
        self.embedder = embedder
        allowed = set(allowed_document_ids)
        chunks = [
            c for doc in documents
            if doc.tenant_id == tenant_id and doc.document_id in allowed
            for c in chunk_document(doc)
        ]
        self.chunks = {c.chunk_id: c for c in chunks}
        if len(self.chunks) != len(chunks):
            raise ValueError("Duplicate chunk IDs")
        self.ids = list(self.chunks)
        if not chunks:
            return
        texts = [c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(texts)
        self.index = TenantFlatIndex(
            tenant_id, chunks, embedder.encode(texts), embedder.model_id
        )

    def rank(self, query, candidate_k=10, dense_floor=0.20):
        if candidate_k < 1 or not -1 <= dense_floor <= 1:
            raise ValueError("Invalid candidate count or score floor")
        if not self.chunks or not query.strip():
            return {name: [] for name in ("lexical", "dense", "hybrid", "reranked")}
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        lexical = sorted(
            ((cid, float(s)) for cid, s in zip(self.ids, scores) if s > 0),
            key=lambda item: (-item[1], item[0])
        )[:candidate_k]
        dense = self.index.search(
            self.embedder.encode([query]), self.tenant_id,
            self.embedder.model_id, k=candidate_k
        )
        lexical_ids = [cid for cid, _ in lexical]
        dense_ids = [hit.chunk.chunk_id for hit in dense if hit.score >= dense_floor]
        fused = reciprocal_rank_fusion([lexical_ids, dense_ids])
        return {"lexical": lexical_ids, "dense": dense_ids,
                "hybrid": [cid for cid, _ in fused],
                "reranked": rerank(query, fused, self.chunks)}


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    docs = load_documents()
    allowed = {d.document_id for d in docs if d.tenant_id == "t1"}
    search = HybridRetriever("t1", allowed, docs, MiniLMEmbedder())
    for name, ranking in search.rank("account access password reset").items():
        print(name, ranking[:3])
