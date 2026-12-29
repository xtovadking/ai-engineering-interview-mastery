import unittest
from importlib.util import find_spec

# CPU deep-learning profile is optional for base-only installations.
TORCH_AVAILABLE = find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from challenges.torch.neural_basics import (
        cnn_shape, tensor_gradients, train_mlp, sequence_challenge
    )


@unittest.skipUnless(TORCH_AVAILABLE, "Install CPU deep-learning profile")
class TestNeuralBasics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cnn_shape(self):
        self.assertEqual(cnn_shape(), (8, 16, 32, 32))

    def test_gradient(self):
        loss, gradient = tensor_gradients()
        self.assertAlmostEqual(loss, 0.69314718, places=6)
        self.assertTrue(torch.allclose(
            gradient, torch.tensor([[-0.5], [0.5]])
        ))

    def test_mlp(self):
        model, _, history, score = train_mlp()
        self.assertEqual(len(history), 20)
        self.assertLess(history[-1], history[0])
        self.assertTrue(0 <= score <= 1)
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ))
        self.assertEqual(tuple(model(torch.zeros(3, 2)).shape), (3, 2))

    def test_sequence(self):
        model, logits, loss = sequence_challenge()
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertGreater(loss, 0)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ))

    def test_padding_invariance(self):
        model, _, _ = sequence_challenge()
        model.eval()
        lengths = torch.tensor([2])
        with torch.no_grad():
            a = model(torch.tensor([[4, 5, 0]]), lengths)
            b = model(torch.tensor([[4, 5, 0, 0, 0]]), lengths)
        self.assertTrue(torch.allclose(a, b))


if __name__ == "__main__":
    unittest.main()
