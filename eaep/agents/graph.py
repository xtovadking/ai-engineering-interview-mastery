"""LangGraph graph; trusted caller supplies ticket and approval principal."""
from dataclasses import dataclass
from typing import TypedDict,NotRequired
from eaep.agents.contracts import ReviewDecision
from eaep.contracts import TicketInput
class WorkflowState(TypedDict):
    call_id:str
    tenant_id:str
    ticket_id:str
    reason:str
    phase:NotRequired[str]
    approved:NotRequired[bool]
    proposal_id:NotRequired[str]
@dataclass(frozen=True)
class WorkflowContext:
    ticket:TicketInput
    actor_id:str
    can_review:bool
def scope(state,context):
    if not context.actor_id or (state["tenant_id"],state["ticket_id"])!=(context.ticket.tenant_id,context.ticket.ticket_id):
        raise PermissionError("Scope mismatch")
def eligible(state,context):
    return (context.ticket.status!="closed" and
            state["reason"] in ("unresolved_incident","repeated_failures") and
            context.ticket.retries>=1)
def validate_review(state,context,decision):
    scope(state,context)
    if not context.can_review or not eligible(state,context):raise PermissionError("Review denied or ticket no longer eligible")
    if any(getattr(decision,k)!=state[k] for k in ("call_id","tenant_id","ticket_id","reason")):raise PermissionError("Review mismatch")
def triage(state,runtime):
    scope(state,runtime.context)
    return {"phase":"closed" if runtime.context.ticket.status=="closed" else "triaged"}
def route_triage(state):return "policy" if state["phase"]=="triaged" else "end"
def policy(state,runtime):
    scope(state,runtime.context)
    t=runtime.context.ticket
    allowed=eligible(state,runtime.context)
    return {"phase":"awaiting_review" if allowed else "not_eligible"}
def route_policy(state):return "review" if state["phase"]=="awaiting_review" else "end"
def review(state,runtime):
    from langgraph.types import interrupt
    raw=interrupt({k:state[k] for k in ("call_id","tenant_id","ticket_id","reason")})
    decision=ReviewDecision.model_validate(raw)
    validate_review(state,runtime.context,decision)
    return {"approved":decision.approved,"phase":"approved" if decision.approved else "rejected"}
def route_review(state):return "stage" if state.get("approved") else "end"
def stage(state,runtime):
    scope(state,runtime.context)
    if not runtime.context.can_review or not state.get("approved") or not eligible(state,runtime.context):raise PermissionError("Stage denied")
    return {"phase":"staged_for_review","proposal_id":f'{state["tenant_id"]}/{state["ticket_id"]}/{state["reason"]}'}
def build_graph(checkpointer):
    from langgraph.graph import StateGraph,START,END
    from langgraph.runtime import Runtime
    # Runtime injection is resolved from annotations on graph nodes.
    for node in (triage,policy,review,stage):
        node.__annotations__["runtime"]=Runtime[WorkflowContext]
    g=StateGraph(WorkflowState,context_schema=WorkflowContext)
    for n in (triage,policy,review,stage):g.add_node(n.__name__,n)
    g.add_edge(START,"triage")
    g.add_conditional_edges("triage",route_triage,{"policy":"policy","end":END})
    g.add_conditional_edges("policy",route_policy,{"review":"review","end":END})
    g.add_conditional_edges("review",route_review,{"stage":"stage","end":END})
    g.add_edge("stage",END)
    return g.compile(checkpointer=checkpointer)
