from agents import function_tool,RunContextWrapper
from mcp import Client
from eaep.agents.sdk_agent import scope_guard
from eaep.agents.contracts import TicketView
from eaep.agents.orchestration import MCPAgentContext
from eaep.mcp.client import read_ticket
@function_tool(tool_input_guardrails=[scope_guard],output_type=TicketView,failure_error_function=None)
async def inspect_ticket_via_mcp(ctx:RunContextWrapper[MCPAgentContext],ticket_id:str)->TicketView:
    """Read the authorized ticket through MCP."""
    state=ctx.context;state.reserve(ticket_id)
    async with Client(state.mcp_target,read_timeout_seconds=5) as client:
        view=await read_ticket(client,ticket_id)
    if (view.status,view.retries)!=(state.ticket.status,state.ticket.retries):raise ValueError("Inconsistent ticket state")
    state.observed_view=view;state.observed_status=view.status
    return view

async def inspect_via_sdk(ticket,target):
    import asyncio
    from agents import Agent,Runner,ModelSettings
    from eaep.agents.fixture_model import ScriptedModel,tool_call,decision
    from eaep.agents.contracts import AgentDecision
    from eaep.agents.sdk_agent import local_config
    context=MCPAgentContext(ticket,ticket.tenant_id,ticket.ticket_id,target)
    model=ScriptedModel([[tool_call("inspect_ticket_via_mcp",{"ticket_id":ticket.ticket_id},"mcp-read")],[decision(ticket.ticket_id,ticket.status,None)]])
    agent=Agent(name="EAEP MCP reader",instructions="Read only the authorized ticket.",model=model,tools=[inspect_ticket_via_mcp],output_type=AgentDecision,model_settings=ModelSettings(parallel_tool_calls=False,max_tokens=300,store=False))
    async with asyncio.timeout(10):
        result=await Runner.run(agent,"Inspect the authorized ticket.",context=context,max_turns=3,run_config=local_config())
    answer=AgentDecision.model_validate(result.final_output)
    if context.observed_view is None or answer.ticket_id!=ticket.ticket_id or answer.observed_status!=context.observed_view.status or answer.proposal_id is not None:
        raise ValueError("Agent output mismatch")
    return context.observed_view
