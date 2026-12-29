import unittest
class OpsTests(unittest.TestCase):
    def test_telemetry(self):
        from eaep.ops.telemetry import Telemetry
        from prometheus_client import generate_latest
        t=Telemetry()
        with t.monitor_stage("worker"):pass
        with self.assertRaises(ValueError):
            with t.monitor_stage("generation"):raise ValueError("synthetic failure")
        self.assertEqual(len(t.exporter.get_finished_spans()),2)
        data=generate_latest(t.registry).decode()
        self.assertIn('outcome="error",stage="generation"',data)

    def test_real_loopback_scrape(self):
        import httpx
        from prometheus_client import start_http_server
        from eaep.ops.telemetry import Telemetry
        t=Telemetry()
        release="a"*64
        with t.monitor_stage("worker",release): pass
        server,thread=start_http_server(0,addr="127.0.0.1",registry=t.registry)
        try:
            response=httpx.get(f"http://127.0.0.1:{server.server_port}/metrics",trust_env=False)
            self.assertEqual(response.status_code,200)
            self.assertIn('eaep_stage_requests_total{outcome="ok",stage="worker"} 1.0',response.text)
            self.assertEqual(t.exporter.get_finished_spans()[0].attributes["eaep.release_id"],release)
        finally:
            server.shutdown();server.server_close();thread.join(timeout=5)
