import os,unittest
@unittest.skipUnless(os.getenv("EAEP_REGISTRY_TEST")=="1","opt-in MLflow version reload")
class RegistryTests(unittest.TestCase):
    def test_gates(self):
        import tempfile
        from eaep.ops.mlflow_train import register
        from eaep.ops.governed_release import rehearse
        with tempfile.TemporaryDirectory() as d:
            register(d)
            r=rehearse("sqlite:///"+d+"/tracking.db")
            self.assertTrue(r["good"]["activated"])
            self.assertFalse(r["rejected"]["activated"])
            self.assertTrue(r["active_preserved"])
            self.assertTrue(r["rollback"]["activated"])
