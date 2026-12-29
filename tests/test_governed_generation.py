import tempfile
import unittest
from pathlib import Path
from hashlib import sha256

from eaep.generation.demo import local_ticket, local_evidence
from eaep.generation.governance import POLICY_TEXT, reviewed_fixture_gate
from eaep.generation.providers.fixture import FixtureProvider
from eaep.generation.providers.base import ProviderFailure
from eaep.generation.routing import Route
from eaep.generation.service import generate_support
from eaep.generation.evaluate import evaluate_suite, evaluate_case


class TestGovernedGeneration(unittest.TestCase):
    def call(self, provider, **kwargs):
        return generate_support(
            local_ticket(), "t1", local_evidence(), [Route(provider, 1000, 400)],
            verify_draft=reviewed_fixture_gate, **kwargs
        )

    def test_full_fixture_suite(self):
        with tempfile.TemporaryDirectory() as d:
            report = evaluate_suite(output=Path(d) / "generation_eval.json")
        self.assertEqual((report["passed"], report["total"]), (12, 12))

    def test_audit_and_review(self):
        result = self.call(FixtureProvider())
        self.assertTrue(result.staff_review_required)
        self.assertEqual(result.audit.outcome, "validated_draft")
        self.assertEqual(result.audit.evidence_ids, ["policy-01"])
        self.assertEqual(result.audit.evidence_sha256["policy-01"],
                         sha256(POLICY_TEXT.encode()).hexdigest())
        self.assertEqual(len(result.audit.prompt_sha256), 64)
        self.assertNotIn("Another tenant", result.model_dump_json())
        self.assertEqual(result.audit.attempts[0].reserved_tokens, 480)
        self.assertEqual(result.audit.input_tokens, 180)

    def test_authorization_precedes_provider(self):
        provider = FixtureProvider()
        with self.assertRaises(PermissionError):
            generate_support(local_ticket(), "t2", local_evidence(),
                             [Route(provider, 1000, 400)], verify_draft=reviewed_fixture_gate)
        self.assertEqual((provider.count_calls, provider.calls), (0, 0))

    def test_budget_and_missing_evidence(self):
        provider = FixtureProvider()
        result = self.call(provider, token_budget=479)
        self.assertEqual(result.audit.outcome, "routing_unavailable")
        self.assertEqual(provider.calls, 0)
        self.assertEqual(result.audit.attempts[0].outcome, "token_budget")
        result = generate_support(
            local_ticket(), "t1", local_evidence()[:1],
            [Route(provider, 1000, 400)], verify_draft=reviewed_fixture_gate
        )
        self.assertEqual(result.audit.outcome, "no_authorized_evidence")
        self.assertEqual(provider.count_calls, 1)
        self.assertEqual(provider.calls, 0)

    def test_fallback_audit(self):
        result = evaluate_case("fallback")
        self.assertEqual([a.outcome for a in result.audit.attempts],
                         ["provider_failure", "completed"])
        self.assertEqual(sum(a.reserved_tokens for a in result.audit.attempts), 960)
        self.assertEqual(result.audit.provider, "fixture-secondary")

    def test_unsupported_claim_not_returned(self):
        result = evaluate_case("unsupported_claim")
        self.assertEqual(result.audit.outcome, "unsupported_draft")
        self.assertEqual(result.response.reply, "")
        self.assertNotIn("already been restored", result.model_dump_json())

    def test_verifier_failure(self):
        def unavailable(*args):
            raise TimeoutError("Verifier unavailable")
        result = generate_support(
            local_ticket(), "t1", local_evidence(),
            [Route(FixtureProvider(), 1000, 400)], verify_draft=unavailable
        )
        self.assertEqual(result.audit.outcome, "verification_unavailable")
        self.assertEqual(result.response.reply, "")

    def test_closed_ticket(self):
        provider = FixtureProvider()
        result = generate_support(
            local_ticket().model_copy(update={"status": "closed"}),
            "t1", local_evidence(), [Route(provider, 1000, 400)],
            verify_draft=reviewed_fixture_gate
        )
        self.assertEqual(result.audit.outcome, "closed_ticket")
        self.assertEqual((provider.count_calls, provider.calls), (0, 0))

    def test_permanent_error_no_fallback(self):
        first = FixtureProvider("primary", ProviderFailure("primary", False, 403))
        second = FixtureProvider("secondary")
        result = generate_support(
            local_ticket(), "t1", local_evidence(),
            [Route(first, 1000, 400), Route(second, 1000, 400)],
            verify_draft=reviewed_fixture_gate
        )
        self.assertEqual(result.audit.outcome, "provider_failure")
        self.assertEqual((first.calls, second.calls), (1, 0))


if __name__ == "__main__":
    unittest.main()
