import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from eaep.capstone import FixtureEncoder, create_app
from eaep.rag.fixture import APPROVED_CHUNK, support_fixture


class CapstoneTests(unittest.TestCase):
    def setUp(self):
        self.token = "synthetic-test-token-0123456789abcdef"
        self.headers = {"X-EAEP-Lab-Token": self.token}
        env = patch.dict(os.environ, {"EAEP_LAB_TOKEN": self.token})
        env.start()
        self.addCleanup(env.stop)

    def test_acceptance(self):
        with TestClient(create_app()) as client:
            for path in ("/health/live", "/health/ready"):
                self.assertEqual(client.get(path).status_code, 200)
            result = client.post("/v1/support/T-10003", headers=self.headers)
            self.assertEqual(result.status_code, 200)
            data = result.json()
            self.assertEqual(data["prediction"]["model_version"], "ticket-urgency-v1")
            self.assertFalse(data["prediction"]["predicted_urgent"])
            self.assertAlmostEqual(data["prediction"]["urgency_probability"],
                                   0.3485544304534433)
            self.assertEqual(data["ticket_status"]["status"], "open")
            self.assertEqual(data["retrieval"]["context_ids"], [APPROVED_CHUNK])
            self.assertEqual(data["generation"]["audit"]["outcome"], "validated_draft")
            self.assertTrue(data["generation"]["staff_review_required"])
            self.assertFalse(data["production_approved"])

    def test_unauthorized_and_other_ticket_never_invoke_provider(self):
        def forbidden():
            raise AssertionError("Provider should not be constructed")
        with TestClient(create_app(provider_factory=forbidden)) as client:
            self.assertEqual(client.post("/v1/support/T-10003").status_code, 401)
            self.assertEqual(client.post("/v1/support/T-other",
                                         headers=self.headers).status_code, 404)

    def test_wrong_embedding_release_fails_closed(self):
        encoder = FixtureEncoder()
        encoder.model_id = "incompatible"
        with TestClient(create_app(encoder=encoder)) as client:
            self.assertEqual(client.get("/health/ready").status_code, 503)
            data = client.post("/v1/support/T-10003", headers=self.headers).json()
            self.assertEqual(data["retrieval"]["status"], "unavailable")
            self.assertEqual(data["generation"]["response"]["status"], "needs_review")
            self.assertEqual(data["provider_count_calls"], 0)
            self.assertEqual(data["provider_generation_calls"], 0)

    def test_forged_citation(self):
        with TestClient(create_app(provider_factory=lambda:
                                   support_fixture(citation="t2/private-02"))) as client:
            data = client.post("/v1/support/T-10003", headers=self.headers).json()
            self.assertEqual(data["generation"]["response"]["status"], "needs_review")
            self.assertEqual(data["generation"]["response"]["reply"], "")
            self.assertTrue(data["generation"]["staff_review_required"])

    def test_missing_token_fails_startup(self):
        with patch.dict(os.environ, {"EAEP_LAB_TOKEN": ""}):
            with self.assertRaises(RuntimeError):
                create_app()
