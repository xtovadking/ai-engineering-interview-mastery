import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import joblib
import pandas as pd
from pydantic import ValidationError

from eaep.contracts import TicketInput
from eaep.ml.train import train_candidate
from eaep.ml.predict import score_ticket
from challenges.ml.diagnostics import compare_training_validation
from challenges.ml.modeling import load_ticket_split


class TestMLCandidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        directory = Path(cls.temp.name)
        cls.report_path = directory / "report.json"
        cls.report = train_candidate(model_dir=directory,
                                     report_path=cls.report_path)
        cls.artifact = directory / cls.report["artifact"]
        # Load only the artifact generated locally in this test.
        cls.bundle = joblib.load(cls.artifact)
        cls.ticket = TicketInput(
            tenant_id="t1", ticket_id="test-1",
            text="Service unavailable", status="open",
            age_hours=30, retries=4
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_frozen_report(self):
        report = self.report
        self.assertEqual(json.loads(self.report_path.read_text()), report)
        self.assertEqual(report["development_rows"], 480)
        self.assertEqual(report["test_rows"], 120)
        self.assertEqual(report["threshold"], 0.4)
        self.assertEqual(report["held_out_metrics"]["confusion_matrix"],
                         [[18, 39], [8, 55]])
        self.assertTrue(report["fixture_gate_passed"])
        self.assertFalse(report["production_approved"])
        self.assertEqual(report["artifact_sha256"],
                         sha256(self.artifact.read_bytes()).hexdigest())
        self.assertFalse(self.bundle["production_approved"])

    def test_prediction_round_trip(self):
        prediction = score_ticket(self.ticket, self.bundle)
        self.assertEqual(prediction.tenant_id, "t1")
        self.assertEqual(prediction.ticket_id, "test-1")
        self.assertEqual(prediction.model_version, "ticket-urgency-v1")
        self.assertTrue(0 <= prediction.urgency_probability <= 1)
        direct = self.bundle["model"].predict_proba(
            pd.DataFrame([self.ticket.model_dump()])[self.bundle["features"]]
        )[0, 1]
        self.assertAlmostEqual(prediction.urgency_probability, direct)
        self.assertEqual(prediction.predicted_urgent,
                         prediction.urgency_probability >= self.bundle["threshold"])

    def test_closed_ticket(self):
        with self.assertRaises(ValueError):
            score_ticket(self.ticket.model_copy(update={"status": "closed"}), self.bundle)

    def test_target_not_accepted(self):
        data = self.ticket.model_dump()
        data["is_urgent"] = 1
        with self.assertRaises(ValidationError):
            TicketInput.model_validate(data)

    def test_development_diagnostics(self):
        X_dev, _, y_dev, _ = load_ticket_split()
        train, validation = compare_training_validation(X_dev, y_dev)
        self.assertTrue(0 <= train <= 1)
        self.assertTrue(0 <= validation <= 1)


if __name__ == "__main__":
    unittest.main()
