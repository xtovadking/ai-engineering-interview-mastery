import unittest,json
from eaep.evaluation.golden import load_golden,structural_pass,id_metrics
from eaep.evaluation.judge_fixture import replay
from eaep.ops.diagnostics import judge_diagnostics
from eaep.security.policy import Principal,scoped_evidence,call_read_tool,redact,secure_generate
from eaep.generation.demo import local_ticket
from eaep.rag.fixture import load_fixture_release,reviewed_rag_gate,support_fixture
from eaep.generation.routing import Route
class EvaluationSecurity(unittest.TestCase):
    def setUp(self):
        self.t=local_ticket();self.p=Principal("reviewer","t1",frozenset({self.t.ticket_id}),frozenset({"policy-01"}),frozenset({"read_ticket"}));self.r=load_fixture_release("local-fixture-no-vector-index")
    def test_golden(self):
        for row in load_golden():self.assertEqual(structural_pass(row),row["expected_structural_pass"])
        self.assertFalse(replay()["g04"]["predicted"])
        self.assertEqual(judge_diagnostics(replay())["false_rejections"],2)
        self.assertEqual(id_metrics({"retrieved_ids":["a","b"],"reference_ids":["a"]}),{"precision":.5,"recall":1.})
    def test_scope(self):
        self.assertEqual([x.evidence_id for x in scoped_evidence(self.p,self.t,self.r)],["t1/policy-01/r1/0-20"])
        with self.assertRaises(PermissionError):scoped_evidence(self.p,self.t.model_copy(update={"tenant_id":"t2"}),self.r)
        denied=Principal("r","t1",self.p.ticket_ids,frozenset(),self.p.permissions)
        self.assertEqual(scoped_evidence(denied,self.t,self.r),[])
        self.assertEqual(redact("EAEP_SECRET_demo"),"[REDACTED]")
    def test_tools(self):
        self.assertEqual(call_read_tool(self.p,self.t,"get_ticket_status",json.dumps({"ticket_id":self.t.ticket_id})).status,"open")
        with self.assertRaises(PermissionError):call_read_tool(self.p,self.t,"approve_refund","{}")
        with self.assertRaises(PermissionError):call_read_tool(self.p,self.t,"get_ticket_status",'{"ticket_id":"other"}')
        with self.assertRaises(ValueError):call_read_tool(self.p,self.t,"get_ticket_status",'{"ticket_id":"T-10003","tenant_id":"t2"}')
    def test_secure_generation(self):
        provider=support_fixture()
        r=secure_generate(self.p,self.t,self.r,[Route(provider,1000,400)],verify_draft=reviewed_rag_gate)
        self.assertEqual(r.audit.outcome,"validated_draft")
        x=secure_generate(self.p,self.t,self.r,[Route(provider,1000,400)],verify_draft=reviewed_rag_gate,token_budget=100)
        self.assertEqual(x.response.status,"needs_review")
