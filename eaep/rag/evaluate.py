"""Actual cached MiniLM retrieval plus deterministic offline generation."""
import json
from pathlib import Path

from eaep.generation.demo import local_ticket
from eaep.generation.routing import Route
from eaep.retrieval.evaluate import read_cases, ranking_metrics
from eaep.retrieval.hybrid import HybridRetriever
from eaep.retrieval.minilm import MiniLMEmbedder
from eaep.rag.fixture import load_fixture_release, reviewed_rag_gate, support_fixture
from eaep.rag.pipeline import AuthorizedScope, run_rag, KnowledgeRelease
from eaep.retrieval.documents import Document


def evaluate():
    import torch
    torch.set_num_threads(1)
    encoder = MiniLMEmbedder()
    release = load_fixture_release()
    ticket = local_ticket()
    allowed = frozenset(d.document_id for d in release.authorized_documents(
        AuthorizedScope("t1", ticket.ticket_id, frozenset(f"policy-0{i}" for i in range(1,7)))))
    recall = []
    for case in read_cases("datasets/golden_retrieval.jsonl"):
        scope = AuthorizedScope(case["tenant_id"], "evaluation", frozenset(case["allowed_ids"]))
        search = HybridRetriever(scope.tenant_id, scope.document_ids,
                                 release.authorized_documents(scope), encoder)
        hits = search.rank(case["query"])["hybrid"]
        if case["relevant_ids"]:
            recall.append(ranking_metrics(hits, case["relevant_ids"], 5)["recall"])

    cases = [
        ("valid", ticket, allowed, release, encoder, support_fixture(), "retrieved", "validated_draft", 1),
        ("no_access", ticket, frozenset(), release, encoder, support_fixture(), "no_evidence", "no_authorized_evidence", 0),
        ("unanswerable", ticket.model_copy(update={"text":"tomorrow's weather forecast in Tokyo"}), allowed,
         release, encoder, support_fixture(), "no_evidence", "no_authorized_evidence", 0),
        ("invented_citation", ticket, allowed, release, encoder, support_fixture(citation="t1/policy-99/r1/0-20"), "retrieved", "invalid_output", 1),
        ("cross_tenant_citation", ticket, allowed, release, encoder, support_fixture(citation="t2/policy-01/r1/0-19"), "retrieved", "invalid_output", 1),
        ("unsupported", ticket, allowed, release, encoder, support_fixture(reply="Your account has already been restored."), "retrieved", "unsupported_draft", 1),
        ("refusal", ticket, allowed, release, encoder, support_fixture(status="refused"), "retrieved", "refused", 1),
        ("closed", ticket.model_copy(update={"status":"closed"}), allowed, release, encoder, support_fixture(), "closed_ticket", "closed_ticket", 0),
        ("model_mismatch", ticket, allowed, KnowledgeRelease.publish([], {}, "wrong-model"),
         encoder, support_fixture(), "unavailable", "no_authorized_evidence", 0),
    ]
    # Publish a replacement revision without authorizing a stale citation.
    changed = Document(tenant_id="t1", document_id="policy-01", revision="r2",
                       text="For account access issues contact the approved support team.")
    new_release = KnowledgeRelease.publish([changed], {("t1","policy-01"):"r2"}, encoder.model_id)
    cases.append(("stale_citation", ticket, allowed, new_release, encoder, support_fixture(),
                  "retrieved","invalid_output",1))
    rows = []
    for name, item, permitted, snapshot, model, provider, expected_retrieval, expected_generation, expected_calls in cases:
        scope = AuthorizedScope(item.tenant_id, item.ticket_id, permitted)
        result = run_rag(item, scope, snapshot, model, [Route(provider,1000,400)],
                         verify_draft=reviewed_rag_gate)
        response = result.generation.response
        ok = (result.retrieval.status == expected_retrieval and
              result.generation.audit.outcome == expected_generation and provider.calls == expected_calls and
              result.generation.staff_review_required and
              set(response.evidence_ids) <= set(result.retrieval.context_ids) and
              (expected_generation == "validated_draft" or not response.reply))
        rows.append({"case":name, "retrieval":result.retrieval.status,
                     "generation":result.generation.audit.outcome, "provider_calls":provider.calls,
                     "context_ids":result.retrieval.context_ids, "passed":ok})
    report = {"profile":"cached_minilm_and_fixture_provider", "release_id":release.release_id,
              "recall_at_5":sum(recall)/len(recall), "answerable_queries":len(recall),
              "cases":rows, "passed":sum(r["passed"] for r in rows), "total":len(rows),
              "live_generation_executed":False, "production_approved":False}
    Path("reports/rag_eval.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result,indent=2))
    if result["passed"] != result["total"] or result["recall_at_5"] < .8:
        raise SystemExit(1)
