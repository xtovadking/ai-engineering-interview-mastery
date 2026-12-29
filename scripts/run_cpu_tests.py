"""Explicit offline CPU profile, excluding optional GPU/provider/agent tests."""
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = [
    "tests.test_generate_data", "tests.test_ticket_api",
    "tests.challenges.test_event_algorithms", "tests.challenges.test_ticket_processing",
    "tests.challenges.test_ml_foundations",
    # Classification comparison requires the optional XGBoost ML profile.
    *[f"tests.challenges.test_ml_modeling.TestMLModeling.test_{name}" for name in
      ("partition", "regression", "clustering", "calibrated_oof", "error_slices", "threshold")],
    "tests.test_ml_candidate", "tests.test_generation", "tests.test_governed_generation",
    "tests.test_retrieval", "tests.test_hybrid_retrieval", "tests.test_rag_pipeline",
    "tests.test_capstone", "tests.test_live_local", "tests.test_reader_recovery", "tests.test_restored_core", "tests.test_agent_integration", "tests.test_evaluation_security", "tests.test_mock_solutions", "tests.test_rubric", "tests.test_readiness", "tests.test_stabilization", "tests.test_educational_release",
]
if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
