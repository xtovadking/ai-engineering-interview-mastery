import unittest
from unittest.mock import MagicMock
import numpy as np

from eaep.retrieval.documents import load_documents
from eaep.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from eaep.retrieval.evaluate import ranking_metrics, citation_membership
from eaep.retrieval.pg import MODEL_ID, vector_literal, search_candidates, DENSE_SQL


class FakeEmbedder:
    model_id = "test-encoder"
    def encode(self, texts):
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


class HybridTests(unittest.TestCase):
    def test_rrf(self):
        scored = reciprocal_rank_fusion([["a", "b", "a"], ["b", "c"]])
        self.assertEqual([cid for cid, _ in scored], ["b", "a", "c"])
        self.assertAlmostEqual(scored[0][1], 1 / 61 + 1 / 62)

    def test_scope(self):
        retriever = HybridRetriever("t1", ["policy-01"], load_documents(), FakeEmbedder())
        for ranking in retriever.rank("account access").values():
            self.assertEqual(ranking, ["t1/policy-01/r1/0-20"])

    def test_empty_scope(self):
        retriever = HybridRetriever("t1", [], load_documents(), FakeEmbedder())
        self.assertTrue(all(not ids for ids in retriever.rank("password").values()))

    def test_metrics(self):
        metrics = ranking_metrics(["x", "a", "b", "a"], ["a", "b"], 3)
        self.assertAlmostEqual(metrics["precision"], 2/3)
        self.assertEqual(metrics["recall"], 1)
        self.assertEqual(metrics["mrr"], .5)
        self.assertLess(metrics["ndcg"], 1)
        with self.assertRaises(ValueError):
            ranking_metrics(["x"], [], 3)

    def test_membership(self):
        self.assertEqual(citation_membership(["a", "z"], ["a"]), .5)
        self.assertIsNone(citation_membership([], ["a"]))

    def test_vector_validation(self):
        self.assertEqual(len(vector_literal([1] * 384).strip("[]").split(",")), 384)
        with self.assertRaises(ValueError):
            vector_literal([1, 2])
        with self.assertRaises(ValueError):
            vector_literal([0] * 384)

    def test_parameterization(self):
        conn = MagicMock()
        conn.execute.return_value.fetchall.return_value = []
        from eaep.rag.fixture import load_fixture_release
        from eaep.rag.release import AuthorizedScope
        release=load_fixture_release()
        search_candidates(conn, AuthorizedScope("t1","T-10003",frozenset({"policy-01"})), release, "query ' content", [1]*384, MODEL_ID)
        call = conn.execute.call_args_list[2]
        self.assertEqual(call.args[0], DENSE_SQL)
        self.assertEqual(call.args[1][1:4], ("t1", ["policy-01"], ["r1"]))
        self.assertEqual(call.args[1][-1], 10)
        lexical = conn.execute.call_args_list[3]
        self.assertEqual(lexical.args[1][0], "query ' content")
        self.assertNotIn("query ' content", lexical.args[0])
