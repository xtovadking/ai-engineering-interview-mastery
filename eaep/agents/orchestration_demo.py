import asyncio
from tempfile import TemporaryDirectory
from eaep.agents.contracts import ReviewDecision
from eaep.agents.graph import WorkflowContext
from eaep.agents.effects import EffectLedger
from eaep.agents.orchestration import stage_approved
from eaep.generation.demo import local_ticket
from eaep.mcp.client import local_stdio,read_ticket
async def main():
    from eaep.agents.mcp_tool import inspect_via_sdk
    from eaep.agents.graph_demo import run
    print(await inspect_via_sdk(local_ticket(),local_stdio()))
    state=dict(call_id="wf-001/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
    context=WorkflowContext(local_ticket(),"reviewer",True)
    decision=ReviewDecision(**state,approved=True)
    with TemporaryDirectory() as d:
        initial,final=await asyncio.to_thread(run,d+"/checkpoint.sqlite")
        assert initial["phase"]=="awaiting_review" and final["phase"]=="staged_for_review"
        ledger=EffectLedger(d+"/effects.sqlite")
        print(stage_approved(state,context,decision,ledger,"wf-001"))
        recovered=EffectLedger(d+"/effects.sqlite")
        print(stage_approved(state,context,decision,recovered,"wf-001"),"effects",recovered.count())
if __name__=="__main__":asyncio.run(main())
