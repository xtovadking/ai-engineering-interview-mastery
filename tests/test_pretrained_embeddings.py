import os
import unittest
import numpy as np


@unittest.skipUnless(os.getenv("EAEP_TEST_PRETRAINED") == "1",
                     "Optional pretrained profile and cached model required")
class TestPretrainedEmbeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import faiss
        from eaep.retrieval.minilm import MiniLMEmbedder
        from eaep.retrieval.documents import load_documents, chunk_document
        from eaep.retrieval.faiss_index import TenantFlatIndex
        torch.set_num_threads(1)
        faiss.omp_set_num_threads(1)
        cls.model = MiniLMEmbedder()
        chunks = [c for d in load_documents() if d.tenant_id == "t1" for c in chunk_document(d)]
        vectors = cls.model.encode([c.text for c in chunks])
        cls.index = TenantFlatIndex("t1",chunks,vectors,cls.model.model_id)

    def test_embeddings(self):
        short = "reset password"
        v = self.model.encode([short])
        mixed = self.model.encode([short, "A longer sentence with several words for a different topic."])
        self.assertEqual(mixed.shape,(2,384))
        self.assertTrue(np.isfinite(mixed).all())
        self.assertTrue(np.allclose(np.linalg.norm(mixed,axis=1),1))
        self.assertTrue(np.allclose(v[0],mixed[0],atol=1e-5))

    def test_semantic_fixture_and_exact_reference(self):
        q = self.model.encode(["account access password reset"])
        hits = self.index.search(q,"t1",self.model.model_id,3)
        exact = np.argsort(-(self.index.vectors @ q[0]))[:3]
        self.assertEqual([h.chunk.chunk_id for h in hits],
                         [self.index.chunks[i].chunk_id for i in exact])
        self.assertEqual(hits[0].chunk.document_id,"policy-01")


if __name__ == "__main__":
    unittest.main()
