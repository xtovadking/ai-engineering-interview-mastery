from heapq import nsmallest
from math import isfinite

from eaep.ml.predict import TicketPrediction
from eaep.security.policy import authorize_ticket


def top_urgent(
    tickets,
    principal,
    scorer,
    *,
    k,
    threshold,
    model_version,
):
    if (
        type(k) is not int
        or k < 1
        or not isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid ranking policy")

    def candidates():
        seen = set()

        for ticket in tickets:
            authorize_ticket(principal, ticket)

            identity = (
                ticket.tenant_id,
                ticket.ticket_id,
            )

            if identity in seen:
                raise ValueError("Duplicate ticket")

            seen.add(identity)

            if ticket.status == "closed":
                continue

            result = TicketPrediction.model_validate(
                scorer(ticket)
            )

            if (
                (
                    result.tenant_id,
                    result.ticket_id,
                    result.model_version,
                )
                != (
                    ticket.tenant_id,
                    ticket.ticket_id,
                    model_version,
                )
                or not isfinite(result.urgency_probability)
                or not 0 <= result.urgency_probability <= 1
                or result.predicted_urgent
                != (result.urgency_probability >= threshold)
            ):
                raise ValueError(
                    "Prediction contract mismatch"
                )

            if result.predicted_urgent:
                yield result

    return nsmallest(
        k,
        candidates(),
        key=lambda result: (
            -result.urgency_probability,
            result.ticket_id,
        ),
    )
from itertools import islice

from eaep.security.policy import scoped_evidence


def select_ranked_sources(
    principal,
    ticket,
    release,
    ranked_ids,
    *,
    top_k=3,
):
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("Invalid top_k")

    allowed = {
        item.evidence_id: item
        for item in scoped_evidence(
            principal,
            ticket,
            release,
        )
    }

    selected = []
    seen = set()

    for evidence_id in islice(ranked_ids, 100):

        if (
            isinstance(evidence_id, str)
            and evidence_id in allowed
            and evidence_id not in seen
        ):
            selected.append(allowed[evidence_id])
            seen.add(evidence_id)

        if len(selected) == top_k:
            break

    return selected
from eaep.generation.service import generate_support
from eaep.security.policy import (
    call_read_tool,
    redact,
    PRIVATE,
)


def answer_with_tool(
    principal,
    ticket,
    release,
    ranked_ids,
    routes,
    *,
    verify_draft,
    proposed_tool=None,
    top_k=3,
):
    sources = select_ranked_sources(
        principal,
        ticket,
        release,
        ranked_ids,
        top_k=top_k,
    )

    view = None

    if (
        proposed_tool is not None
        and ticket.status != "closed"
    ):
        name, arguments_json = proposed_tool

        view = call_read_tool(
            principal,
            ticket,
            name,
            arguments_json,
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

    result = generate_support(
        clean_ticket,
        principal.tenant_id,
        sources,
        routes,
        verify_draft=gate,
    )

    return result, view
