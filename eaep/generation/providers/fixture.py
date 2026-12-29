import json

from eaep.generation.contracts import ProviderResult
from eaep.generation.governance import REVIEWED_SUMMARY, REVIEWED_REPLY


class FixtureProvider:
    """Deterministic offline provider; no model inference, no network."""
    def __init__(self, name="fixture", outcome=None):
        self.name = name
        self.model = "support-fixture-v1"
        self.outcome = outcome
        self.calls = 0
        self.count_calls = 0

    def count_input(self, request, timeout):
        self.count_calls += 1
        return 180  # illustrative count, not model tokenization

    def generate(self, request, timeout):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if self.outcome is not None:
            return self.outcome
        return ProviderResult(
            status="completed",
            text=json.dumps({
                "status": "draft",
                "summary": REVIEWED_SUMMARY,
                "reply": REVIEWED_REPLY,
                "evidence_ids": ["policy-01"],
                "review_reason": ""
            }),
            provider=self.name, model=self.model,
            response_id="fixture-response",
            input_tokens=180, output_tokens=70
        )

    generate_stream = generate
