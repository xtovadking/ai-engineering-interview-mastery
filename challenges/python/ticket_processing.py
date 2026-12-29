from collections.abc import Iterable
from typing import TypedDict

class TicketEvent(TypedDict):
    tenant_id: str
    ticket_id: str
    event_seq: int
    status: str

def latest_ticket_events(
    events: Iterable[TicketEvent],
) -> dict[tuple[str, str], TicketEvent]:
    latest: dict[tuple[str, str], TicketEvent] = {}

    for event in events:
        key = (event["tenant_id"], event["ticket_id"])
        previous = latest.get(key)
        if previous is None or event["event_seq"] > previous["event_seq"]:
            latest[key] = event

    return latest
