from hashlib import sha256
import json
from pathlib import Path

from eaep.generation.contracts import ProviderResult
from eaep.generation.governance import POLICY_TEXT, REVIEWED_SUMMARY, REVIEWED_REPLY
from eaep.generation.providers.fixture import FixtureProvider
from eaep.retrieval.documents import load_documents
from eaep.retrieval.pg import MODEL_ID
from eaep.rag.release import KnowledgeRelease

APPROVED_CHUNK = "t1/policy-01/r1/0-20"


def load_fixture_release(model_id=MODEL_ID):
    docs = load_documents()
    metadata = json.loads(Path("datasets/knowledge_release.json").read_text())
    corpus_hash = sha256(Path("datasets/knowledge.jsonl").read_bytes()).hexdigest()
    if metadata["schema_version"] != 1 or metadata["dataset_sha256"] != corpus_hash:
        raise ValueError("Knowledge release corpus mismatch")
    active = {(d["tenant_id"], d["document_id"]): d["revision"]
              for d in metadata["active_revisions"]}
    if len(active) != len(metadata["active_revisions"]):
        raise ValueError("Duplicate active document")
    return KnowledgeRelease.publish(docs, active, model_id)


def reviewed_rag_gate(ticket, request, response):
    """Exact reviewed fixture, not a general semantic verification engine."""
    evidence = json.loads(request.input_text)["evidence"]
    return (
        ticket.tenant_id == "t1"
        and ticket.text.casefold() == "cannot access account"
        and response.evidence_ids == [APPROVED_CHUNK]
        and any(x["evidence_id"] == APPROVED_CHUNK and x["text"] == POLICY_TEXT
                for x in evidence)
        and response.summary == REVIEWED_SUMMARY
        and response.reply == REVIEWED_REPLY
    )


def support_fixture(citation=APPROVED_CHUNK, reply=REVIEWED_REPLY, status="completed"):
    return FixtureProvider(outcome=ProviderResult(
        status=status, text=json.dumps({
            "status": "draft", "summary": REVIEWED_SUMMARY,
            "reply": reply, "evidence_ids": [citation], "review_reason": ""
        }) if status == "completed" else "",
        provider="fixture", model="support-fixture-v1",
        response_id="fixture-response", input_tokens=180, output_tokens=70
    ))
