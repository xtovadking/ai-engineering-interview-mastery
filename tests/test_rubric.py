import csv
import unittest
from pathlib import Path
from mock.score import weighted_score

RUBRIC = Path(__file__).resolve().parents[1] / "mock/rubrics.csv"
with RUBRIC.open(encoding="utf-8") as f:
    KEYS = [row["competency"] for row in csv.DictReader(f)]

class TestRubric(unittest.TestCase):
    def test_example(self):
        self.assertEqual(weighted_score(dict(zip(KEYS, [4, 3, 3, 3, 2, 4]))), 81.25)
    def test_bounds(self):
        self.assertEqual(weighted_score(dict.fromkeys(KEYS, 0)), 0)
        self.assertEqual(weighted_score(dict.fromkeys(KEYS, 4)), 100)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            weighted_score({})
        invalid = dict.fromkeys(KEYS, 4)
        invalid[KEYS[0]] = 5
        with self.assertRaises(ValueError):
            weighted_score(invalid)
