from typing import Literal
from pydantic import BaseModel, ConfigDict

Reason = Literal["repeated_failures", "unresolved_incident"]
TicketStatus = Literal["open", "pending", "closed"]


class TicketArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    ticket_id: str


class EscalationArgs(TicketArgs):
    reason: Reason


class TicketView(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    ticket_id: str
    status: TicketStatus
    retries: int


class EscalationProposal(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    proposal_id: str
    ticket_id: str
    reason: Reason
    status: Literal["staged_for_review"]


class ReviewDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    call_id: str
    tenant_id: str
    ticket_id: str
    reason: Reason
    approved: bool


class AgentDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    ticket_id: str
    disposition: Literal["review_required"]
    observed_status: TicketStatus | None
    proposal_id: str | None
