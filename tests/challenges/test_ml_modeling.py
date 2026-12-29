import unittest
import numpy as np
from sklearn.metrics import recall_score
from challenges.ml.modeling import (
    load_ticket_split, classification_challenge,
    regression_challenge, clustering_challenge
)
from challenges.ml.evaluation import (
    calibrated_oof, choose_threshold, evaluate_threshold, error_slices
)


class TestMLModeling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.X_test, cls.y, cls.y_test = load_ticket_split()

    def test_partition(self):
        self.assertEqual((len(self.X), len(self.X_test)), (480, 120))
        self.assertFalse(set(self.X.index) & set(self.X_test.index))
        self.assertEqual(list(self.X), ["text", "age_hours", "retries"])

    def test_classification(self):
        results = classification_challenge(self.X, self.y)
        self.assertEqual(set(results), {"logistic", "forest", "xgboost"})
        self.assertTrue(all(0 <= x <= 1 for x in results.values()))

    def test_regression(self):
        results = regression_challenge()
        self.assertTrue(0 <= results["ridge"] < results["median"])

    def test_clustering(self):
        labels, score = clustering_challenge(self.X)
        self.assertEqual(len(labels), len(self.X))
        self.assertEqual(len(set(labels)), 3)
        self.assertTrue(-1 <= score <= 1)

    def test_calibrated_oof(self):
        probabilities = calibrated_oof(self.X, self.y)
        self.assertEqual(probabilities.shape, (len(self.X),))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_error_slices(self):
        probabilities = np.zeros(len(self.X))
        slices = error_slices(self.X, self.y, probabilities, 0.5)
        self.assertEqual(slices["tickets"].sum(), len(self.X))
        self.assertEqual(slices["missed_urgent"].sum(), int(self.y.sum()))

    def test_threshold(self):
        y = [0, 0, 1, 1]
        p = [0.1, 0.4, 0.6, 0.9]
        threshold = choose_threshold(y, p)
        result = evaluate_threshold(y, p, threshold)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(recall_score(y, np.array(p) >= threshold), 1)
        with self.assertRaises(ValueError):
            choose_threshold(y, p, minimum_recall=1.1)


if __name__ == "__main__":
    unittest.main()
