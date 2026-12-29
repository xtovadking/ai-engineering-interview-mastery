import asyncio
from eaep.generation.demo import local_ticket
from eaep.agents.sdk_agent import AgentContext, ReviewDecision, build_agent, run_agent, resume_after_review
from eaep.agents.fixture_model import ScriptedModel, tool_call, decision


async def main():
    ticket = local_ticket()
    context = AgentContext(ticket.tenant_id, ticket.ticket_id, ticket)
    model = ScriptedModel([
        [tool_call("get_ticket_status", {"ticket_id":ticket.ticket_id}, "read1")],
        [tool_call("stage_escalation", {"ticket_id":ticket.ticket_id,
                                       "reason":"unresolved_incident"}, "stage1")],
        [decision(ticket.ticket_id, "open", f"t1/{ticket.ticket_id}/unresolved_incident")]
    ])
    agent = build_agent(model)
    pending = await run_agent(agent, "Inspect ticket and propose an escalation.", context)
    print("Awaiting approval:",len(pending.interruptions), "proposals:",len(context.proposals))
    outcome = await resume_after_review(agent, pending,
        decision=ReviewDecision(call_id="stage1", tenant_id="t1", ticket_id=ticket.ticket_id,
                                reason="unresolved_incident", approved=True))
    print(outcome.final_output.model_dump_json())
    print("executed tools:",context.calls, "staged proposals:",len(context.proposals))


if __name__ == "__main__":
    asyncio.run(main())
