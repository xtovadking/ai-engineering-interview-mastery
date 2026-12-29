import unittest
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F
    from challenges.torch.attention import (
        scaled_attention, sinusoidal_positions, toy_bpe, attention_demo
    )


@unittest.skipUnless(TORCH_AVAILABLE, "Install CPU deep-learning profile")
class TestAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_worked_example(self):
        out, weights = attention_demo()
        self.assertEqual(tuple(out.shape), (1, 2))
        self.assertTrue(torch.allclose(
            weights, torch.tensor([[.401112, .197776, .401112]]), atol=1e-5
        ))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(1)))
        self.assertTrue(torch.allclose(
            out, torch.tensor([[2.406672, 2.0]]), atol=1e-5
        ))

    def test_causal_and_reference(self):
        torch.manual_seed(17)
        query, key, value = (torch.randn(2, 3, 4, 8) for _ in range(3))
        mask = torch.ones(4, 4, dtype=torch.bool).tril()
        out, weights = scaled_attention(query, key, value, mask)
        self.assertEqual(tuple(out.shape), (2, 3, 4, 8))
        self.assertTrue((weights.masked_select(~mask) == 0).all())
        expected = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_padding_and_empty_row(self):
        x = torch.randn(2, 3, 4)
        mask = torch.tensor([[[True, True, False]],
                             [[True, False, False]]])
        out, weights = scaled_attention(x, x, x, mask)
        self.assertTrue((weights.masked_select(~mask) == 0).all())
        with self.assertRaises(ValueError):
            scaled_attention(x, x, x, torch.zeros(3, 3, dtype=torch.bool))

    def test_positions(self):
        encoding = sinusoidal_positions(3, 4)
        self.assertEqual(tuple(encoding.shape), (3, 4))
        self.assertTrue(torch.equal(encoding[0], torch.tensor([0.,1.,0.,1.])))
        self.assertFalse(torch.equal(encoding[0], encoding[1]))
        with self.assertRaises(ValueError):
            sinusoidal_positions(3, 3)

    def test_fixed_merges(self):
        merges = [("l", "o"), ("lo", "w")]
        self.assertEqual(toy_bpe("lower", merges), ["low", "e", "r"])
        self.assertEqual(toy_bpe("low", merges), ["low"])
        self.assertEqual(toy_bpe("other", merges), list("other"))


if __name__ == "__main__":
    unittest.main()
