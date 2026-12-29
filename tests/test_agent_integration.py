import unittest,tempfile
from eaep.agents.effects import EffectLedger
from eaep.agents.graph import WorkflowContext
from eaep.agents.contracts import ReviewDecision
from eaep.agents.orchestration import stage_approved
from eaep.generation.demo import local_ticket
class AgentIntegration(unittest.TestCase):
    def test_replay_and_deny(self):
        state=dict(call_id="wf-001/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
        ctx=WorkflowContext(local_ticket(),"reviewer",True)
        with tempfile.TemporaryDirectory() as d:
            ledger=EffectLedger(d+"/effects.sqlite")
            with self.assertRaises(PermissionError):stage_approved(state,ctx,ReviewDecision(**state,approved=False),ledger,"wf-001")
            self.assertEqual(stage_approved(state,ctx,ReviewDecision(**state,approved=True),ledger,"wf-001")[1],"created")
            recovered=EffectLedger(d+"/effects.sqlite")
            self.assertEqual(stage_approved(state,ctx,ReviewDecision(**state,approved=True),recovered,"wf-001")[1],"existing")
            self.assertEqual(recovered.count(),1)
            with self.assertRaises(ValueError):stage_approved(state,WorkflowContext(local_ticket(),"other",True),ReviewDecision(**state,approved=True),recovered,"wf-001")

    def test_revoked_or_no_longer_eligible(self):
        state=dict(call_id="wf-002/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
        with tempfile.TemporaryDirectory() as d:
            ledger=EffectLedger(d+"/effects.sqlite")
            approval=ReviewDecision(**state,approved=True)
            for ctx in (WorkflowContext(local_ticket(),"reviewer",False),
                        WorkflowContext(local_ticket().model_copy(update={"retries":0}),"reviewer",True)):
                with self.assertRaises(PermissionError):stage_approved(state,ctx,approval,ledger,"wf-002")
            self.assertEqual(ledger.count(),0)
