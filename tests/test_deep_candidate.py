import json
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from torch import nn
    from eaep.contracts import TicketInput
    from eaep.deep.transformer import (
        build_vocabulary, encode_texts, TicketGRUClassifier, TicketTransformer
    )
    from eaep.deep.train import train_models, train_epoch
    from eaep.deep.predict import load_candidate, score_ticket


@unittest.skipUnless(TORCH_AVAILABLE, "Install CPU deep-learning profile")
class TestDeepCandidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        cls.report_path = cls.directory / "report.json"
        cls.report = train_models(model_dir=cls.directory, report_path=cls.report_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_vocabulary(self):
        vocab = build_vocabulary(["Service failed", "Retry"])
        ids, lengths = encode_texts(["Service novel", ""], vocab, max_length=4)
        self.assertEqual(ids[0].tolist(), [vocab["service"], 1, 0, 0])
        self.assertEqual(ids[1].tolist(), [1, 0, 0, 0])
        self.assertEqual(lengths.tolist(), [2, 1])

    def test_padding(self):
        x = torch.tensor([[2, 3, 0]])
        longer = torch.tensor([[2, 3, 0, 0, 0]])
        lengths = torch.tensor([2])
        numeric = torch.zeros(1, 2)
        for model in (TicketGRUClassifier(5), TicketTransformer(5)):
            model.eval()
            with torch.no_grad():
                a = model(x, lengths, numeric)
                b = model(longer, lengths, numeric)
            self.assertEqual(tuple(a.shape), (1, 2))
            self.assertTrue(torch.allclose(a, b, atol=1e-6))
        with self.assertRaises(ValueError):
            TicketTransformer(5)(torch.zeros(1, 3, dtype=torch.long),
                                 torch.zeros(1, dtype=torch.long), numeric)

    def test_report_and_reload(self):
        self.assertEqual(json.loads(self.report_path.read_text()), self.report)
        self.assertEqual(self.report["training_rows"], 360)
        self.assertEqual(self.report["development_validation_rows"], 120)
        self.assertEqual(self.report["reserved_test_rows"], 120)
        self.assertFalse(self.report["production_approved"])
        ticket = TicketInput(
            tenant_id="t1", ticket_id="test-2", text="Service unavailable",
            status="open", age_hours=30, retries=4
        )
        for name, expected in (("gru", [[22,35],[12,51]]), ("transformer", [[20,37],[8,55]])):
            result = self.report["models"][name]
            self.assertEqual(result["held_out_metrics"]["confusion_matrix"], expected)
            self.assertLess(result["last_loss"], result["first_loss"])
            model, metadata = load_candidate(self.directory / result["artifact"])
            prediction = score_ticket(ticket, model, metadata)
            self.assertEqual(prediction.model_version, metadata["model_version"])
            self.assertTrue(0 <= prediction.urgency_probability <= 1)
            self.assertEqual(prediction.predicted_urgent,
                             prediction.urgency_probability >= metadata["threshold"])
            self.assertFalse(metadata["production_approved"])
            with self.assertRaises(ValueError):
                score_ticket(ticket.model_copy(update={"status": "closed"}), model, metadata)

    def test_checksum_rejection(self):
        path = self.directory / self.report["models"]["gru"]["artifact"]
        data = path.read_bytes()
        try:
            path.write_bytes(data + b"invalid")
            with self.assertRaises(ValueError):
                load_candidate(path)
        finally:
            path.write_bytes(data)

    def test_nonfinite_guard(self):
        model = TicketGRUClassifier(5)
        # A NaN numeric feature deliberately bypasses normal TicketInput validation.
        batches = [(torch.tensor([[2, 3]]), torch.tensor([2]),
                    torch.tensor([[float("nan"), 0.0]]), torch.tensor([1]))]
        with self.assertRaises(FloatingPointError):
            train_epoch(model, batches, torch.optim.AdamW(model.parameters()),
                        nn.CrossEntropyLoss())


if __name__ == "__main__":
    unittest.main()
