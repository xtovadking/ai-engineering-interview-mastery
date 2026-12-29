import json
from eaep.contracts import TicketInput
from eaep.generation.contracts import Evidence, ProviderResult
from eaep.generation.prompting import build_request
from eaep.generation.validation import validate_response


def example_request():
    ticket = TicketInput(
        tenant_id="t1", ticket_id="T-10003",
        text="Cannot access account", status="open",
        age_hours=2, retries=1
    )
    sources = [
        Evidence(tenant_id="t2", evidence_id="private-02",
                 text="Another tenant's private account procedure."),
        Evidence(tenant_id="t1", evidence_id="oversize-01",
                 text="X" * 2000),
        Evidence(tenant_id="t1", evidence_id="policy-01",
                 text="For account access issues, ask the customer to use the approved password reset process. Escalate if access is not restored.")
    ]
    return build_request(ticket, "t1", sources, max_input_bytes=1800)


def example_completed_response():
    # Explicitly a fixture; no model or network call.
    return ProviderResult(status="completed", text=json.dumps({
        "status": "draft",
        "summary": "Customer cannot access account.",
        "reply": "Please use the approved password reset process. If access is not restored, our support team can review the issue.",
        "evidence_ids": ["policy-01"],
        "review_reason": ""
    }))


if __name__ == "__main__":
    request = example_request()
    print("Prompt version:", request.prompt_version)
    print("Included evidence IDs:", request.evidence_ids)
    print("Local bytes:", len(request.instructions.encode("utf-8")) + len(request.input_text.encode("utf-8")))
    print("Validated fixture:", validate_response(example_completed_response(), request).model_dump_json())
