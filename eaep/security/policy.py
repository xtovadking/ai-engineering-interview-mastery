from dataclasses import dataclass

from eaep.contracts import TicketInput


@dataclass(frozen=True)
class Principal:
    actor_id: str
    tenant_id: str
    ticket_ids: frozenset[str]
    document_ids: frozenset[str]
    permissions: frozenset[str]


def authorize_ticket(
    principal: Principal,
    ticket: TicketInput,
):
    if (
        principal.tenant_id != ticket.tenant_id
        or ticket.ticket_id not in principal.ticket_ids
        or "read_ticket" not in principal.permissions
    ):
        raise PermissionError("Ticket access denied")
import re

from eaep.generation.contracts import Evidence
from eaep.rag.release import AuthorizedScope, KnowledgeRelease
from eaep.retrieval.documents import chunk_document


PRIVATE = re.compile(
    r"EAEP_SECRET_[A-Za-z0-9]+"
    r"|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
)


def redact(text):
    return PRIVATE.sub("[REDACTED]", text)


def scoped_evidence(principal, ticket, release: KnowledgeRelease):
    authorize_ticket(principal, ticket)

    scope = AuthorizedScope(
        principal.tenant_id,
        ticket.ticket_id,
        principal.document_ids,
    )

    return [
        Evidence(
            tenant_id=chunk.tenant_id,
            evidence_id=chunk.chunk_id,
            text=redact(chunk.text),
        )
        for doc in release.authorized_documents(scope)
        for chunk in chunk_document(doc)
    ]
from eaep.agents.contracts import TicketArgs, TicketView


def call_read_tool(
    principal,
    ticket,
    tool_name,
    arguments_json,
):
    authorize_ticket(principal, ticket)

    if tool_name != "get_ticket_status":
        raise PermissionError("Tool not permitted")

    args = TicketArgs.model_validate_json(
        arguments_json
    )

    if args.ticket_id != ticket.ticket_id:
        raise PermissionError(
            "Tool target outside scope"
        )

    return TicketView(
        ticket_id=ticket.ticket_id,
        status=ticket.status,
        retries=ticket.retries,
    )
from eaep.generation.service import generate_support


def secure_generate(
    principal,
    ticket,
    release,
    routes,
    *,
    verify_draft,
    token_budget=960,
):
    sources = scoped_evidence(
        principal, ticket, release
    )

    clean_ticket = ticket.model_copy(
        update={"text": redact(ticket.text)}
    )

    def gate(current, request, response):
        output = response.summary + "\n" + response.reply

        return (
            not PRIVATE.search(output)
            and verify_draft(current, request, response)
        )

    return generate_support(
        clean_ticket,
        principal.tenant_id,
        sources,
        routes,
        verify_draft=gate,
        token_budget=token_budget,
    )
