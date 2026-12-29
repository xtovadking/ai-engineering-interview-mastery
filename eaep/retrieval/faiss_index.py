from dataclasses import dataclass
import faiss
import numpy as np

from eaep.retrieval.documents import Chunk, load_documents, chunk_document
from eaep.retrieval.embed import LocalLSAEmbedder, normalize_rows


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class TenantFlatIndex:
    def __init__(self, tenant_id, chunks, vectors, model_id):
        if not chunks or any(c.tenant_id != tenant_id for c in chunks):
            raise PermissionError("Index must contain only its tenant's authorized chunks")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk identifiers")
        self.tenant_id = tenant_id
        self.chunks = tuple(chunks)
        self.model_id = model_id
        self.vectors = normalize_rows(vectors)
        if len(self.vectors) != len(self.chunks):
            raise ValueError("Vector/chunk count mismatch")
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, vector, authorized_tenant, model_id, k=3):
        if authorized_tenant != self.tenant_id:
            raise PermissionError("Unauthorized tenant index")
        if model_id != self.model_id:
            raise ValueError("Embedding model mismatch")
        if k < 1:
            raise ValueError("k must be positive")
        query = normalize_rows(vector)
        if query.shape != (1, self.index.d):
            raise ValueError("Query dimension or batch size mismatch")
        scores, ids = self.index.search(query, min(k, self.index.ntotal))
        return [
            SearchHit(self.chunks[int(i)], float(score))
            for score, i in zip(scores[0], ids[0]) if i >= 0
        ]


def build_local_index(tenant_id, documents=None):
    if documents is None:
        documents = load_documents()
    chunks = [
        chunk for doc in documents if doc.tenant_id == tenant_id
        for chunk in chunk_document(doc)
    ]
    if not chunks:
        raise ValueError("No authorized documents")
    texts = [c.text for c in chunks]
    embedder = LocalLSAEmbedder().fit(texts)
    vectors = embedder.encode(texts)
    return embedder, TenantFlatIndex(tenant_id, chunks, vectors, embedder.model_id)


def ann_recall_demo():
    rng = np.random.default_rng(17)
    vectors = normalize_rows(rng.normal(size=(512, 16)))
    queries = normalize_rows(rng.normal(size=(20, 16)))
    exact = faiss.IndexFlatIP(16)
    exact.add(vectors)
    _, truth = exact.search(queries, 5)

    hnsw = faiss.IndexHNSWFlat(16, 8, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 40
    hnsw.add(vectors)
    recalls = {}
    for effort in (8, 64):
        hnsw.hnsw.efSearch = effort
        _, predicted = hnsw.search(queries, 5)
        recalls[effort] = np.mean([
            len(set(a) & set(b)) / 5
            for a, b in zip(truth, predicted)
        ])
    return recalls


if __name__ == "__main__":
    faiss.omp_set_num_threads(1)
    embedder, index = build_local_index("t1")
    query = embedder.encode(["account access password reset"])
    print("Index dimensions:", index.index.d, "chunks:", index.index.ntotal)
    for hit in index.search(query, "t1", embedder.model_id):
        print(hit.chunk.chunk_id, round(hit.score, 4))
    print("ANN recall fixture:", ann_recall_demo())
