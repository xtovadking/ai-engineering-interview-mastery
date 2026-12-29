"""SDK tests are optional when the isolated agent profile is not installed."""
import asyncio
import importlib.util
import unittest

if importlib.util.find_spec("agents") is None:
    raise unittest.SkipTest("Install environment/requirements-agents.txt to run SDK tests")

from agents import MaxTurnsExceeded
from eaep.generation.demo import local_ticket
from eaep.agents.sdk_agent import (
    AgentContext, ReviewDecision, get_ticket_status, stage_escalation,
    build_agent, run_agent, resume_after_review
)
from eaep.agents.fixture_model import ScriptedModel, tool_call, decision


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ticket = local_ticket()
        self.id = self.ticket.ticket_id
        self.context = AgentContext("t1", self.id, self.ticket)
        self.proposal_id = f"t1/{self.id}/unresolved_incident"

    def read(self, ticket_id=None, call_id="read1", **extra):
        return tool_call("get_ticket_status", {"ticket_id":ticket_id or self.id, **extra}, call_id)

    def stage(self, ticket_id=None, reason="unresolved_incident"):
        return tool_call("stage_escalation", {"ticket_id":ticket_id or self.id, "reason":reason}, "stage1")

    def approval(self, approved=True, **override):
        data = dict(call_id="stage1", tenant_id="t1", ticket_id=self.id,
                    reason="unresolved_incident", approved=approved)
        data.update(override)
        return ReviewDecision(**data)

    async def run_script(self, turns, **options):
        model = ScriptedModel(turns)
        return await run_agent(build_agent(model), "Inspect support ticket.", self.context, **options)

    def test_schema_excludes_trusted_context(self):
        schema = get_ticket_status.params_json_schema
        self.assertEqual(set(schema["properties"]), {"ticket_id"})
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(stage_escalation.params_json_schema["properties"]), {"ticket_id","reason"})

    async def test_read_success(self):
        result = await self.run_script([[self.read()], [decision(self.id, "open")]])
        self.assertEqual(result.final_output.observed_status, "open")
        self.assertEqual(self.context.calls, 1)

    async def test_cross_scope_and_extra_args_denied(self):
        result = await self.run_script([[self.read("wrong")],
            [self.read(call_id="read2", tenant_id="t2")], [decision(self.id)]])
        self.assertEqual(self.context.calls, 0)
        self.assertIsNone(result.final_output.observed_status)
        self.assertEqual(len(result.tool_input_guardrail_results), 2)

    async def test_invalid_reason_preapproval_rejected(self):
        result = await self.run_script([[self.stage(reason="arbitrary_action")],[decision(self.id)]])
        self.assertEqual(result.interruptions, [])
        self.assertFalse(self.context.proposals)
        self.assertEqual(self.context.calls,0)

    async def test_unauthorized_stage_rejected_before_approval(self):
        result = await self.run_script([[self.stage("wrong")],[decision(self.id)]])
        self.assertEqual(result.interruptions, [])
        self.assertEqual(self.context.calls,0)

    async def test_pause_and_approve(self):
        model = ScriptedModel([[self.read()],[self.stage()],
                               [decision(self.id,"open",self.proposal_id)]])
        agent = build_agent(model)
        pending = await run_agent(agent, "Review.", self.context)
        self.assertEqual(len(pending.interruptions),1)
        self.assertEqual(self.context.calls,1)
        self.assertFalse(self.context.proposals)
        completed = await resume_after_review(agent,pending,decision=self.approval())
        self.assertEqual(completed.final_output.proposal_id,self.proposal_id)
        self.assertEqual(self.context.calls,2)
        self.assertEqual(len(self.context.proposals),1)
        self.assertEqual(self.ticket.status,"open")

    async def test_pause_and_reject(self):
        agent = build_agent(ScriptedModel([[self.stage()],[decision(self.id)]]))
        pending = await run_agent(agent,"Review.",self.context)
        self.assertEqual(len(pending.interruptions),1)
        result = await resume_after_review(agent,pending,decision=self.approval(False))
        self.assertFalse(self.context.proposals)
        self.assertEqual(self.context.calls,0)
        self.assertIsNone(result.final_output.proposal_id)

    async def test_mismatched_approval(self):
        agent = build_agent(ScriptedModel([[self.stage()],[decision(self.id)]]))
        pending = await run_agent(agent,"Review.",self.context)
        with self.assertRaises(PermissionError):
            await resume_after_review(agent,pending,decision=self.approval(call_id="other"))
        self.assertEqual(self.context.calls,0)
        self.assertFalse(self.context.proposals)

    async def test_closed_ticket_denied(self):
        self.context.ticket = self.ticket.model_copy(update={"status":"closed"})
        result = await self.run_script([[self.stage()],[decision(self.id)]])
        self.assertEqual(result.interruptions,[])
        self.assertFalse(self.context.proposals)

    async def test_tool_budget(self):
        self.context.max_tool_calls=1
        result=await self.run_script([[self.read()],[self.read(call_id="read2")],
                                      [decision(self.id,"open")]])
        self.assertEqual(self.context.calls,1)
        self.assertEqual(result.final_output.observed_status,"open")

    async def test_max_turns(self):
        model = ScriptedModel([[self.read(call_id="loop1")],
                               [self.read(call_id="loop2")]],repeat=True)
        with self.assertRaises(MaxTurnsExceeded):
            await run_agent(build_agent(model),"Loop",self.context,max_turns=2)
        self.assertEqual(model.calls,2)

    async def test_unobserved_status_and_invented_proposal(self):
        for output in (decision(self.id,"closed"),decision(self.id,None,"invented")):
            with self.assertRaises(ValueError):
                await self.run_script([[output]])

    async def test_trusted_scope_mismatch(self):
        self.context.tenant_id="t2"
        model=ScriptedModel([[decision(self.id)]])
        with self.assertRaises(PermissionError):
            await run_agent(build_agent(model),"Inspect",self.context)
        self.assertEqual(model.calls,0)

    async def test_timeout(self):
        class SlowModel(ScriptedModel):
            async def get_response(self,*args,**kwargs):
                await asyncio.sleep(1)
                return await super().get_response(*args,**kwargs)
        with self.assertRaises(TimeoutError):
            await run_agent(build_agent(SlowModel([[decision(self.id)]])),
                            "Inspect",self.context,timeout_seconds=.02)
        self.assertEqual(self.context.calls,0)
