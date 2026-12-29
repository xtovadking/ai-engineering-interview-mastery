from eaep.generation.contracts import GenerationRequest, ProviderResult, SupportResponse

MAX_RESPONSE_BYTES = 8192


def validate_response(result: ProviderResult, request: GenerationRequest) -> SupportResponse:
    if result.status != "completed":
        raise ValueError("Generation did not complete successfully")
    if len(result.text.encode("utf-8")) > MAX_RESPONSE_BYTES:
        raise ValueError("Generated response exceeds local size limit")

    response = SupportResponse.model_validate_json(result.text)

    if not set(response.evidence_ids).issubset(request.evidence_ids):
        raise ValueError("Response cites unavailable evidence")

    # The draft is still for staff review, never a direct external action.
    return response
