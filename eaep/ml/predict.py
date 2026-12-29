import pandas as pd
from pydantic import BaseModel, Field

from eaep.contracts import TicketInput


class TicketPrediction(BaseModel):
    tenant_id: str
    ticket_id: str
    urgency_probability: float = Field(ge=0, le=1)
    predicted_urgent: bool
    model_version: str


def score_ticket(ticket: TicketInput, bundle: dict) -> TicketPrediction:
    """Offline candidate scoring; not a production authorization decision."""
    if ticket.status == "closed":
        raise ValueError("Closed tickets are outside the scoring domain")

    features = pd.DataFrame([ticket.model_dump()])[bundle["features"]]
    probability = float(bundle["model"].predict_proba(features)[0, 1])

    return TicketPrediction(
        tenant_id=ticket.tenant_id,
        ticket_id=ticket.ticket_id,
        urgency_probability=probability,
        predicted_urgent=probability >= bundle["threshold"],
        model_version=bundle["model_version"]
    )
