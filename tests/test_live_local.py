"""Real loopback HTTP only; no external service, no user credentials."""
import os,secrets,socket,subprocess,sys,time,unittest
from contextlib import contextmanager
import httpx
def ephemeral_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));return sock.getsockname()[1]
@contextmanager
def local_process(args,port,ready,path_token=None):
    env=os.environ.copy()
    if path_token:env["EAEP_LAB_TOKEN"]=path_token
    proc=subprocess.Popen([sys.executable,*args],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(trust_env=False,timeout=2,base_url=f"http://127.0.0.1:{port}") as c:
            for _ in range(100):
                if proc.poll() is not None:raise RuntimeError("Local service exited before readiness")
                try:
                    if c.get(ready).status_code==200:break
                except httpx.TransportError:pass
                time.sleep(.1)
            else:raise RuntimeError("Local service did not become ready")
            yield c
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
class LiveCapstone(unittest.TestCase):
    def test_http_capstone(self):
        from eaep.rag.fixture import APPROVED_CHUNK
        port=ephemeral_port();token=secrets.token_hex(32)
        with local_process(["-m","uvicorn","eaep.capstone:create_app","--factory","--host","127.0.0.1","--port",str(port)],port,"/health/ready",token) as c:
            self.assertEqual(c.get("/health/live").status_code,200)
            self.assertEqual(c.post("/v1/support/T-10003").status_code,401)
            self.assertEqual(c.post("/v1/support/T-other",headers={"X-EAEP-Lab-Token":token}).status_code,404)
            r=c.post("/v1/support/T-10003",headers={"X-EAEP-Lab-Token":token});self.assertEqual(r.status_code,200);d=r.json()
            self.assertEqual(d["retrieval"]["context_ids"],[APPROVED_CHUNK])
            self.assertEqual(d["generation"]["audit"]["outcome"],"validated_draft")
            self.assertEqual(d["ticket_status"]["status"],"open")
            self.assertFalse(d["production_approved"])
