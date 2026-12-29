import unittest
import numpy as np
from challenges.math.ml_foundations import linear_scores, describe_variance, quadratic_step

class TestMLFoundations(unittest.TestCase):
    def test_linear_scores(self):
        features = np.array([[2.0, 3.0], [4.0, 1.0]])
        weights = np.array([0.4, -0.1])
        np.testing.assert_allclose(linear_scores(features, weights), [0.5, 1.5])

    def test_variance(self):
        mean, population, sample = describe_variance(np.array([2.0, 4.0, 6.0]))
        self.assertEqual(mean, 4)
        self.assertAlmostEqual(population, 8 / 3)
        self.assertAlmostEqual(sample, 4)
        with self.assertRaises(ValueError):
            describe_variance(np.array([1.0]))

    def test_descent(self):
        new_w = quadratic_step(0, 3, 0.1)
        self.assertAlmostEqual(new_w, 0.6)
        self.assertAlmostEqual((new_w - 3) ** 2, 5.76)
        self.assertLess((new_w - 3) ** 2, 9)

    def test_prevalence_example(self):
        positive = 100
        negative = 900
        true_positive = int(positive * .8)
        false_positive = int(negative * .05)
        self.assertEqual((true_positive, false_positive), (80, 45))
        self.assertAlmostEqual(true_positive/(true_positive+false_positive), .64)
