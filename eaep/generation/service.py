import json
from hashlib import sha256
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field

from eaep.contracts import TicketInput
from eaep.generation.contracts import Evidence, SupportResponse
from eaep.generation.prompting import PROMPT_VERSION, build_request
from eaep.generation.routing import (
    generate_with_fallback, RoutingUnavailable, Route, RouteAttempt
)
from eaep.generation.providers.base import ProviderFailure
from eaep.generation.validation import validate_response


class GenerationAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    tenant_id: str
    ticket_id: str
    prompt_version: str
    evidence_ids: list[str]
    prompt_sha256: str | None = None
    evidence_sha256: dict[str, str] = Field(default_factory=dict)
    attempts: list[RouteAttempt] = Field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    response_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    outcome: str


class GovernedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    response: SupportResponse
    audit: GenerationAudit
    staff_review_required: Literal[True] = True


def generate_support(
    ticket: TicketInput, authorized_tenant: str, sources: list[Evidence],
    approved_routes: list[Route], *, verify_draft,
    token_budget=960, deadline_seconds=15, max_input_bytes=1800,
    max_output_tokens=300, streaming=False
) -> GovernedResponse:
    # authorized_tenant and approved_routes must come from trusted application policy.
    if ticket.tenant_id != authorized_tenant:
        raise PermissionError("Ticket belongs to another tenant")

    audit = GenerationAudit(
        request_id=str(uuid4()), tenant_id=ticket.tenant_id,
        ticket_id=ticket.ticket_id, prompt_version=PROMPT_VERSION,
        evidence_ids=[], outcome="started"
    )

    def finish(response, outcome):
        return GovernedResponse(
            response=response, audit=audit.model_copy(update={"outcome": outcome})
        )

    def review(outcome):
        # Never propagate rejected model text, including model-supplied review reasons.
        return finish(
            SupportResponse(status="needs_review", summary="Support review required.",
                            reply="", evidence_ids=[],
                            review_reason=outcome),
            outcome
        )

    if ticket.status == "closed":
        return review("closed_ticket")

    try:
        request = build_request(
            ticket, authorized_tenant, sources,
            max_input_bytes=max_input_bytes, max_output_tokens=max_output_tokens
        )
    except (ValueError, OSError):
        return review("context_rejected")
    audit.prompt_version = request.prompt_version
    audit.evidence_ids = request.evidence_ids
    audit.prompt_sha256 = sha256(request.instructions.encode("utf-8")).hexdigest()
    audit.evidence_sha256 = {
        item["evidence_id"]: sha256(item["text"].encode("utf-8")).hexdigest()
        for item in json.loads(request.input_text)["evidence"]
    }

    if not request.evidence_ids:
        return review("no_authorized_evidence")

    try:
        result = generate_with_fallback(
            request, approved_routes, token_budget=token_budget,
            deadline_seconds=deadline_seconds, streaming=streaming, attempts=audit.attempts
        )
    except TimeoutError:
        return review("deadline_exceeded")
    except ProviderFailure as exc:
        audit.provider = exc.provider
        return review("provider_failure")
    except RoutingUnavailable:
        return review("routing_unavailable")
    except ValueError:
        return review("routing_rejected")

    audit.provider = result.provider
    audit.model = result.model
    audit.response_id = result.response_id
    audit.input_tokens = result.input_tokens
    audit.output_tokens = result.output_tokens

    if result.status != "completed":
        return review(result.status)
    try:
        response = validate_response(result, request)
    except ValueError:
        return review("invalid_output")
    if response.status == "needs_review":
        return review("model_requested_review")
    try:
        supported = verify_draft(ticket, request, response)
    except (ValueError, RuntimeError, TimeoutError):
        return review("verification_unavailable")
    if not supported:
        return review("unsupported_draft")

    return finish(response, "validated_draft")
