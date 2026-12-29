import unittest
from pathlib import Path
class OptimizationTests(unittest.TestCase):
    def test_training_and_benchmark_artifacts(self):
        import torch
        from eaep.optimization.lora import train
        from eaep.optimization.benchmark import benchmark
        report=train(download=False)
        self.assertEqual(report["updates"],12)
        for variant in ("fp32","int8"):
            b=benchmark(variant)
            self.assertGreater(b["serialized_state_bytes"],0)
            self.assertIn("heldout",b)
            self.assertEqual(b["input_dtype"], "float32")
            self.assertEqual(b["quantized_linear_layers"] > 0, variant == "int8")
        from eaep.optimization.release import assess
        self.assertFalse(assess()["production_approved"])
