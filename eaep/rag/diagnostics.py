def diagnose_trace(*, expected_model_id, observed_model_id, relevant_ids,
                   candidate_ids, context_ids, generation_outcome,
                   retrieval_status):
    """Offline diagnosis using judged labels, not an online relevance oracle."""
    if expected_model_id != observed_model_id:
        return "embedding_contract_mismatch"
    if retrieval_status == "unavailable":
        return "retrieval_unavailable"
    if retrieval_status == "closed_ticket":
        return "closed_ticket"
    relevant = set(relevant_ids)
    if not relevant:
        return "no_judged_evidence" if not context_ids else "inspect_irrelevant_context"
    if not relevant.issubset(candidate_ids):
        return "retrieval_miss"
    if not relevant.issubset(context_ids):
        return "context_omission"
    if generation_outcome == "invalid_output":
        return "schema_or_citation_failure"
    if generation_outcome == "unsupported_draft":
        return "grounding_failure"
    if generation_outcome != "validated_draft":
        return "inspect_generation_or_policy"
    return "fixture_supported_draft"
