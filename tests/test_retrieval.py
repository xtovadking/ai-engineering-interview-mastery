import unittest
from importlib.util import find_spec
from hashlib import sha256

import numpy as np
from eaep.retrieval.documents import Document, load_documents, chunk_document
from eaep.retrieval.embed import LocalLSAEmbedder, normalize_rows

FAISS_AVAILABLE = find_spec("faiss") is not None
if FAISS_AVAILABLE:
    import faiss
    from eaep.retrieval.faiss_index import TenantFlatIndex, build_local_index, ann_recall_demo


class TestDocumentEmbedding(unittest.TestCase):
    def test_dataset(self):
        docs = load_documents()
        self.assertEqual(len(docs), 9)
        self.assertEqual(len([d for d in docs if d.tenant_id == "t1"]), 6)

    def test_chunk_boundaries(self):
        doc = Document(tenant_id="t1", document_id="test", revision="r1",
                       text="one two three four five six seven eight")
        chunks = chunk_document(doc, max_words=4, overlap=1)
        self.assertEqual([(c.word_start,c.word_end) for c in chunks],
                         [(0,4),(3,7),(6,8)])
        self.assertEqual(chunks[1].text, "four five six seven")
        self.assertEqual(chunks[0].source_sha256, sha256(doc.text.encode()).hexdigest())
        self.assertEqual(chunk_document(doc, 4, 1), chunks)
        with self.assertRaises(ValueError):
            chunk_document(doc, 4, 4)

    def test_vector_normalization(self):
        result = normalize_rows([[3,4],[1,0]])
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.allclose(np.linalg.norm(result,axis=1),1))
        for invalid in ([[0,0]], [[np.nan,0]], [1,2]):
            with self.assertRaises(ValueError):
                normalize_rows(invalid)

    def test_embedding_identity(self):
        model = LocalLSAEmbedder(2).fit(["account password reset","billing invoice payment"])
        vectors = model.encode(["account password"])
        self.assertEqual(vectors.shape,(1,2))
        self.assertTrue(np.allclose(np.linalg.norm(vectors,axis=1),1))
        self.assertEqual(model.model_id, LocalLSAEmbedder(2).fit(
            ["account password reset","billing invoice payment"]
        ).model_id)
        self.assertNotEqual(model.model_id, LocalLSAEmbedder(2).fit(
            ["account password reset","billing invoice changed"]
        ).model_id)
        with self.assertRaises(ValueError):
            model.encode(["xyzzyplugh"])


@unittest.skipUnless(FAISS_AVAILABLE, "Install retrieval profile")
class TestFaissRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        faiss.omp_set_num_threads(1)
        cls.embedder, cls.index = build_local_index("t1")

    def test_exact_result(self):
        q = self.embedder.encode(["account access password reset"])
        hits = self.index.search(q, "t1", self.embedder.model_id, k=3)
        brute = np.argsort(-(self.index.vectors @ q[0]))[:3]
        self.assertEqual([h.chunk.chunk_id for h in hits],
                         [self.index.chunks[i].chunk_id for i in brute])
        self.assertEqual(hits[0].chunk.document_id, "policy-01")
        self.assertTrue(np.allclose([h.score for h in hits],
                                    (self.index.vectors @ q[0])[brute]))
        self.assertEqual(len(self.index.search(q, "t1", self.embedder.model_id, k=99)), 7)

    def test_tenant_and_model_guards(self):
        q = self.embedder.encode(["account access password reset"])
        with self.assertRaises(PermissionError):
            self.index.search(q,"t2",self.embedder.model_id)
        with self.assertRaises(ValueError):
            self.index.search(q,"t1","different-model")
        with self.assertRaises(ValueError):
            self.index.search([[1,0]],"t1",self.embedder.model_id)
        other = next(d for d in load_documents() if d.tenant_id=="t2")
        with self.assertRaises(PermissionError):
            TenantFlatIndex("t1", [chunk_document(other)[0]], [[1,0]], "fixture")

    def test_ann_reference(self):
        result = ann_recall_demo()
        self.assertTrue(all(0 <= x <= 1 for x in result.values()))
        self.assertGreaterEqual(result[64], 0.9)


if __name__ == "__main__":
    unittest.main()
