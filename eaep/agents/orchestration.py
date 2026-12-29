from dataclasses import dataclass
from eaep.agents.contracts import TicketView,ReviewDecision
from eaep.agents.graph import WorkflowContext,validate_review
from eaep.contracts import TicketInput
@dataclass
class MCPAgentContext:
    ticket: TicketInput
    tenant_id:str
    ticket_id:str
    mcp_target:object
    max_tool_calls:int=3
    calls:int=0
    observed_view:TicketView|None=None
    observed_status:str|None=None
    def check(self,ticket_id):
        if (self.tenant_id,self.ticket_id)!=(self.ticket.tenant_id,self.ticket.ticket_id) or ticket_id!=self.ticket_id:raise PermissionError("Scope mismatch")
    def reserve(self,ticket_id):
        self.check(ticket_id)
        if self.calls>=self.max_tool_calls:raise ValueError("Tool budget exhausted")
        self.calls+=1
def stage_approved(state,context,decision,ledger,workflow_id):
    validate_review(state,context,decision)
    if not decision.approved:raise PermissionError("Approval required")
    if state["call_id"]!=workflow_id+"/stage-escalation":raise ValueError("Invalid workflow call")
    payload={k:state[k] for k in ("tenant_id","ticket_id","call_id","reason")}
    payload.update(workflow_id=workflow_id,actor_id=context.actor_id,action="stage_escalation",status="staged_for_review")
    return ledger.record(context.ticket.tenant_id,workflow_id,state["call_id"],payload)
