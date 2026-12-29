from fastapi import FastAPI
from eaep.contracts import TicketInput, TicketAssessment

app = FastAPI(title="EAEP")

async def read_retry_limit(tenant_id: str) -> int:
    # Local fixture; production implementations may await a policy store.
    return 3

@app.post("/tickets/review", response_model=TicketAssessment)
async def review_ticket(ticket: TicketInput) -> TicketAssessment:
    retry_limit = await read_retry_limit(ticket.tenant_id)
    requires_review = ticket.status != "closed" and (
        ticket.retries >= retry_limit or ticket.age_hours >= 24
    )
    return TicketAssessment(
        tenant_id=ticket.tenant_id,
        ticket_id=ticket.ticket_id,
        requires_review=requires_review,
    )
