from typing import Protocol

from eaep.generation.contracts import GenerationRequest, ProviderResult


class TextProvider(Protocol):
    name: str
    model: str

    def count_input(self, request: GenerationRequest, timeout: float) -> int: ...
    def generate(self, request: GenerationRequest, timeout: float) -> ProviderResult: ...
    def generate_stream(self, request: GenerationRequest, timeout: float) -> ProviderResult: ...


class ProviderFailure(RuntimeError):
    def __init__(self, provider, retryable, status_code=None):
        super().__init__(f"{provider} request failed")
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


def classify_status(code):
    return code in {408, 429, 500, 502, 503, 504, 529}


def response_schema():
    # Portable structural subset; stricter limits and cross-field rules remain local.
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["draft", "needs_review"]},
            "summary": {"type": "string"},
            "reply": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "review_reason": {"type": "string"}
        },
        "required": ["status", "summary", "reply", "evidence_ids", "review_reason"],
        "additionalProperties": False
    }
