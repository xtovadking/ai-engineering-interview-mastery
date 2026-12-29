import unittest
from unittest.mock import MagicMock
import numpy as np

from eaep.generation.demo import local_ticket
from eaep.generation.routing import Route
from eaep.rag.pipeline import AuthorizedScope, KnowledgeRelease, run_rag
from eaep.rag.fixture import load_fixture_release, reviewed_rag_gate, support_fixture, APPROVED_CHUNK
from eaep.rag.diagnostics import diagnose_trace
from eaep.retrieval.documents import Document, load_documents


class TestEncoder:
    model_id = "test-local-encoder"
    def encode(self, texts):
        return np.asarray([[1., 0.] for _ in texts], dtype=np.float32)


class RagTests(unittest.TestCase):
    def setUp(self):
        self.ticket = local_ticket()
        self.model = TestEncoder()
        self.release = load_fixture_release(self.model.model_id)
        self.provider = support_fixture()
        self.scope = AuthorizedScope("t1", self.ticket.ticket_id, frozenset({"policy-01"}))

    def run_case(self, **kw):
        args = dict(ticket=self.ticket, scope=self.scope, release=self.release,
                    embedder=self.model, routes=[Route(self.provider, 1000, 400)],
                    verify_draft=reviewed_rag_gate)
        args.update(kw)
        return run_rag(**args)

    def test_draft_and_provenance(self):
        result = self.run_case()
        self.assertEqual(result.retrieval.context_ids, [APPROVED_CHUNK])
        self.assertEqual(result.generation.audit.outcome, "validated_draft")
        self.assertEqual(set(result.generation.audit.evidence_sha256), {APPROVED_CHUNK})
        self.assertTrue(result.generation.staff_review_required)

    def test_wrong_ticket_or_tenant(self):
        for tenant, ticket in [("t2",self.ticket.ticket_id), ("t1","another")]:
            with self.assertRaises(PermissionError):
                self.run_case(scope=AuthorizedScope(tenant,ticket,frozenset({"policy-01"})))
        self.assertEqual(self.provider.count_calls,0)

    def test_no_access(self):
        result = self.run_case(scope=AuthorizedScope("t1",self.ticket.ticket_id,frozenset()))
        self.assertEqual(result.retrieval.status,"no_evidence")
        self.assertEqual(result.generation.response.reply,"")
        self.assertEqual(self.provider.count_calls,0)

    def test_model_mismatch(self):
        wrong = KnowledgeRelease.publish([], {}, "different")
        result = self.run_case(release=wrong)
        self.assertEqual(result.retrieval.status,"unavailable")
        self.assertEqual(self.provider.count_calls,0)

    def test_revision_release(self):
        docs = load_documents()
        active = Document(tenant_id="t1",document_id="policy-01",revision="r2",
                          text="Contact account access support for approved assistance.")
        release = KnowledgeRelease.publish(docs+[active],{("t1","policy-01"):"r2"}, self.model.model_id)
        # Mutating the input after publication cannot change snapshot content.
        active.text = "Unapproved mutation"
        self.assertEqual(release.authorized_documents(self.scope)[0].revision,"r2")
        self.assertNotEqual(release.authorized_documents(self.scope)[0].text,active.text)
        result = self.run_case(release=release)
        self.assertTrue(all("/r2/" in cid for cid in result.retrieval.context_ids))
        self.assertEqual(result.generation.audit.outcome,"invalid_output")

    def test_missing_active_revision(self):
        with self.assertRaises(ValueError):
            KnowledgeRelease.publish(load_documents(),{("t1","policy-01"):"r9"},self.model.model_id)

    def test_unsupported_with_valid_citation(self):
        provider = support_fixture(reply="Your account has already been restored.")
        result = self.run_case(routes=[Route(provider,1000,400)])
        self.assertEqual(result.generation.audit.outcome,"unsupported_draft")
        self.assertEqual(result.generation.response.reply,"")

    def test_cross_tenant_or_unknown_citation(self):
        for citation in ("t2/policy-01/r1/0-19","t1/policy-99/r1/0-20"):
            result = self.run_case(routes=[Route(support_fixture(citation=citation),1000,400)])
            self.assertEqual(result.generation.audit.outcome,"invalid_output")
            self.assertEqual(result.generation.response.reply,"")

    def test_retrieval_exception(self):
        encoder = MagicMock()
        encoder.model_id = self.model.model_id
        encoder.encode.side_effect = RuntimeError("backend unavailable")
        result = self.run_case(embedder=encoder)
        self.assertEqual(result.retrieval.status,"unavailable")
        self.assertEqual(self.provider.count_calls,0)

    def test_context_budget(self):
        result = self.run_case(max_input_bytes=1)
        self.assertEqual(result.generation.audit.outcome,"context_rejected")
        self.assertEqual(result.retrieval.context_ids,[])
        self.assertEqual(self.provider.count_calls,0)

    def test_closed_ticket(self):
        result = self.run_case(ticket=self.ticket.model_copy(update={"status":"closed"}))
        self.assertEqual(result.retrieval.status,"closed_ticket")
        self.assertEqual(self.provider.count_calls,0)

    def test_diagnostic(self):
        args = dict(expected_model_id="a",observed_model_id="a",relevant_ids=["x"],
                    candidate_ids=["x"],context_ids=[],generation_outcome="unsupported_draft",
                    retrieval_status="retrieved")
        self.assertEqual(diagnose_trace(**args),"context_omission")
        args["context_ids"]=["x"]
        self.assertEqual(diagnose_trace(**args),"grounding_failure")
        args["observed_model_id"]="b"
        self.assertEqual(diagnose_trace(**args),"embedding_contract_mismatch")
