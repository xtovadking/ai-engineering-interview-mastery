from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tenant_id: str = Field(min_length=1)
    ticket_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    status: Literal["open", "pending", "closed"]
    age_hours: float = Field(ge=0, allow_inf_nan=False)
    retries: int = Field(ge=0)

class TicketAssessment(BaseModel):
    tenant_id: str
    ticket_id: str
    requires_review: bool


class TicketRecord(TicketInput):
    is_urgent: Literal[0, 1]
