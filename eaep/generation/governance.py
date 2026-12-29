import json

from eaep.contracts import TicketInput
from eaep.generation.contracts import GenerationRequest, SupportResponse

POLICY_TEXT = (
    "For account access issues, ask the customer to use the approved password "
    "reset process. Escalate if access is not restored."
)
REVIEWED_SUMMARY = "Customer cannot access account."
REVIEWED_REPLY = (
    "Please use the approved password reset process. If access is not restored, "
    "our support team can review the issue."
)


def reviewed_fixture_gate(
    ticket: TicketInput, request: GenerationRequest, response: SupportResponse
) -> bool:
    """Conservative exact-match educational policy, not general entailment."""
    evidence = json.loads(request.input_text)["evidence"]
    return (
        ticket.text.casefold() == "cannot access account"
        and response.evidence_ids == ["policy-01"]
        and any(
            item["evidence_id"] == "policy-01" and item["text"] == POLICY_TEXT
            for item in evidence
        )
        and response.summary == REVIEWED_SUMMARY
        and response.reply == REVIEWED_REPLY
    )
