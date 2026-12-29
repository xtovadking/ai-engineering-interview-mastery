import unittest
from mock.readiness import assess
from mock.score import weighted_score

RATINGS = {"Technical accuracy":3,"Problem formulation and reasoning":3,
           "Implementation correctness":4,"Architectural trade-offs":3,
           "Production reliability and security":2,"Technical communication":3}

class ReadinessTests(unittest.TestCase):
    def test_score(self):
        self.assertEqual(weighted_score(RATINGS), 77.5)
    def test_critical_gate(self):
        self.assertEqual(assess(RATINGS,scope_passed=True,evidence_passed=True,recovery_passed=False),
            {"score":77.5,"assessment":"Critical competency requires correction"})
    def test_pass_gate(self):
        self.assertEqual(assess(RATINGS,scope_passed=True,evidence_passed=True,recovery_passed=True)["assessment"],
                         "Good preparation; targeted revision")
    def test_nonboolean_gate(self):
        with self.assertRaises(ValueError):
            assess(RATINGS,scope_passed=True,evidence_passed=True,recovery_passed=1)
