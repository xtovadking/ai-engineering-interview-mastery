import json
from hashlib import sha256
from pathlib import Path

from eaep.contracts import TicketInput
from eaep.generation.contracts import Evidence, GenerationRequest

PROMPT_VERSION = "support-response-v1"
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
MAX_EVIDENCE = 10


def load_instructions():
    manifest = json.loads((PROMPT_DIR / "manifest.json").read_text())
    entry = manifest["prompts"][PROMPT_VERSION]
    payload = (PROMPT_DIR / entry["file"]).read_bytes()
    if sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("Prompt checksum mismatch")
    return payload.decode("utf-8").strip()


def serialize_context(ticket, evidence):
    return json.dumps(
        {
            "ticket": {"text": ticket.text, "status": ticket.status},
            "evidence": [
                {"evidence_id": item.evidence_id, "text": item.text}
                for item in evidence
            ]
        },
        ensure_ascii=False, separators=(",", ":")
    )


def build_request(ticket: TicketInput, authorized_tenant: str,
                  sources: list[Evidence], max_input_bytes=1800,
                  max_output_tokens=300) -> GenerationRequest:
    # authorized_tenant must come from an already authorized identity.
    if ticket.tenant_id != authorized_tenant:
        raise PermissionError("Ticket belongs to another tenant")

    instructions = load_instructions()
    selected = []
    seen = set()

    def fits(items):
        payload = serialize_context(ticket, items)
        return len(instructions.encode("utf-8")) + len(payload.encode("utf-8")) <= max_input_bytes

    if not fits(selected):
        raise ValueError("Base request exceeds local input budget")

    for item in sources:
        if item.tenant_id != authorized_tenant:
            continue
        if item.evidence_id in seen:
            raise ValueError("Duplicate evidence identifier within tenant")
        seen.add(item.evidence_id)
        if len(selected) < MAX_EVIDENCE and fits(selected + [item]):
            selected.append(item)

    return GenerationRequest(
        prompt_version=PROMPT_VERSION,
        instructions=instructions,
        input_text=serialize_context(ticket, selected),
        evidence_ids=[item.evidence_id for item in selected],
        max_output_tokens=max_output_tokens
    )
