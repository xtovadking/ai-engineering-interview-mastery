import unittest
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None
if TORCH_AVAILABLE:
    import math
    import torch
    from challenges.torch.pretraining import causal_language_model_loss


@unittest.skipUnless(TORCH_AVAILABLE, "Install CPU deep-learning profile")
class TestPretraining(unittest.TestCase):
    def test_shifted_targets(self):
        ids = torch.tensor([[1, 2, 3, 4]])
        logits = torch.zeros(1, 4, 6)
        aligned = logits.clone()
        for position, target in enumerate([2, 3, 4]):
            aligned[0, position, target] = 8
        self.assertLess(causal_language_model_loss(aligned, ids).item(), 0.01)
        logits.requires_grad_()
        loss = causal_language_model_loss(logits, ids)
        self.assertAlmostEqual(loss.item(), math.log(6), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[:, -1, :] == 0).all())


if __name__ == "__main__":
    unittest.main()
