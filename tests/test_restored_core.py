"""Focused no-paid-key tests of reconstructed code; optional profiles separate."""
import unittest,tempfile,asyncio,json
from pathlib import Path
from unittest.mock import MagicMock
from design.estimates import capacity
from design.senior_estimates import generation_capacity,token_cost
from eaep.distributed.reliability import summarize,Replica,choose_replica
from eaep.distributed.jobs import SQLiteStore,make_job,Conflict
from eaep.distributed.cache import MemoryCache
from eaep.distributed.worker import work_once
from eaep.generation.demo import local_ticket
from eaep.ops.release import trusted_ml_candidate
from eaep.ml.predict import score_ticket
from eaep.security.policy import Principal
from eaep.rag.fixture import load_fixture_release
from eaep.rag.release import AuthorizedScope
from eaep.retrieval.pg import search_candidates,MODEL_ID
from eaep.optimization.lora import encode_example,load_rows
from eaep.optimization.release import assess
from eaep.ops.drift import check_age_shift
from eaep.cases.recommend import recommend
from eaep.cases.multimodal import rank_authorized
from challenges.timed import top_urgent,select_ranked_sources
class Tests(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(capacity(240000,8,.2,1024,10,.7)["active_replicas"],4)
        self.assertEqual(generation_capacity(172800,.30,12,3,.6,1.5)["replicas_for_single_loss"],5)
        self.assertEqual(str(token_cost(51840,1100,250,"2","8")),"217.728")
        with self.assertRaises(ValueError):capacity(1,1,1,1,0,.7)
    def test_reliability(self):
        self.assertEqual(choose_replica([Replica("a","v",True,10,100),Replica("b","v",True,5,100)],"v",10).name,"b")
        self.assertAlmostEqual(summarize([{"success":True,"latency_ms":100},{"success":False,"latency_ms":5}],.9,100)["availability"],.5)
    def test_pg_scope(self):
        scope=AuthorizedScope("t1","T-10003",frozenset({"policy-01"}));release=load_fixture_release()
        conn=MagicMock();conn.execute.return_value.fetchall.return_value=[]
        search_candidates(conn,scope,release,"query",[1]*384,MODEL_ID)
        for call in conn.execute.call_args_list[2:]:
            self.assertIn("revision",call.args[0]);self.assertIn(["r1"],call.args[1]);self.assertIn(["policy-01"],call.args[1])
        denied=AuthorizedScope("t1","T-10003",frozenset())
        self.assertEqual(search_candidates(conn,denied,release,"x",[1]*384,MODEL_ID),([],[]))
    def test_mask(self):
        class T:
            eos_token_id=1;pad_token_id=0
            def encode(self,s,add_special_tokens=False):return [ord(c)%40+2 for c in s]
        row=encode_example(T(),"test","routine")
        self.assertEqual(len(row["labels"]),96);self.assertEqual(sum(x!=-100 for x in row["labels"]),9)
        rows=load_rows();self.assertEqual([sum(x["split"]==s for x in rows) for s in ("train","validation","test")],[24,8,8])
    def test_release_pending(self):
        # On a fresh reconstruction, missing benchmark evidence means fail closed.
        from eaep.optimization.release import heldout_reasons
        p={"heldout_accuracy_floor":.75,"heldout_review_recall_floor":.75}
        self.assertTrue(heldout_reasons({"accuracy":.25,"review_recall":.25},{"accuracy":.5,"review_recall":.5},p))
    def test_drift(self):
        self.assertEqual(check_age_shift([1]*20+[6]*20+[24]*10,[1]*5+[6]*15+[24]*30)["distance"],.4)
    def test_ranking(self):
        t=local_ticket();p=Principal("r","t1",frozenset({t.ticket_id}),frozenset({"policy-01"}),frozenset({"read_ticket"}))
        report,bundle=trusted_ml_candidate()
        self.assertEqual(top_urgent([t],p,lambda a:score_ticket(a,bundle),k=1,threshold=report["threshold"],model_version=report["model_version"]),[])
        with self.assertRaises(ValueError):top_urgent([t,t],p,lambda a:score_ticket(a,bundle),k=1,threshold=report["threshold"],model_version=report["model_version"])
        r=load_fixture_release("local-fixture-no-vector-index")
        self.assertEqual(len(select_ranked_sources(p,t,r,["t2/invalid","t1/policy-01/r1/0-20","t1/policy-01/r1/0-20"])),1)
    def test_multimodal(self):
        c=[{"id":"a","tenant":"x"},{"id":"b","tenant":"y"}]
        self.assertEqual(rank_authorized(c,[[1,0],[1,0]],[1,0],"x"),[("a",1.)])
class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_queue(self):
        report,bundle=trusted_ml_candidate();release=report["artifact_sha256"];t=local_ticket()
        with tempfile.TemporaryDirectory() as d:
            s=SQLiteStore(d+"/jobs.sqlite");j=make_job(t,"key",release);a=await s.submit(j)
            self.assertEqual(a["job_id"],(await s.submit(j))["job_id"])
            with self.assertRaises(Conflict):await s.submit(make_job(t.model_copy(update={"retries":5}),"key",release))
            self.assertIsNone(await s.get("t2",a["job_id"]))
            class BrokenCache:
                async def get(self,k):raise OSError()
                async def put(self,k,v):raise OSError()
            self.assertEqual(await work_once(s,BrokenCache(),lambda t:score_ticket(t,bundle),release,report["model_version"],report["threshold"]),"complete")
            self.assertEqual((await s.get("t1",a["job_id"]))["state"],"complete")
    async def test_recovery(self):
        from eaep.distributed.recovery import rehearse
        self.assertTrue((await rehearse())["old_lease_rejected"])

class APITests(unittest.TestCase):
    def test_admission_and_result_isolation(self):
        from fastapi.testclient import TestClient
        from eaep.distributed.api import create_app
        import secrets
        t=local_ticket();key1=secrets.token_hex(32);key2=secrets.token_hex(32)
        with tempfile.TemporaryDirectory() as d:
            client=TestClient(create_app(SQLiteStore(d+"/jobs.sqlite"),"v",{key1:"t1",key2:"t2"}))
            h={"Authorization":"Bearer "+key1,"Idempotency-Key":"sample"};body=t.model_dump()
            a=client.post("/predictions",json=body,headers=h);self.assertEqual(a.status_code,202)
            self.assertEqual(client.post("/predictions",json=body,headers=h).json()["job_id"],a.json()["job_id"])
            self.assertEqual(client.post("/predictions",json={**body,"retries":2},headers=h).status_code,409)
            self.assertEqual(client.post("/predictions",json={**body,"tenant_id":"t2"},headers=h).status_code,403)
            self.assertEqual(client.get("/predictions/"+a.json()["job_id"],headers={"Authorization":"Bearer "+key2}).status_code,404)
            # Non-ASCII bearer data must never surface a server-side compare_digest error.
            denied=client.get("/predictions/"+a.json()["job_id"],headers=[(b"Authorization",b"Bearer \xff")])
            self.assertEqual(denied.status_code,401)

    def test_api_transient_store_failure_is_503(self):
        from fastapi.testclient import TestClient
        from eaep.distributed.api import create_app
        from unittest.mock import AsyncMock
        import secrets
        class Transient(Exception):pass
        token=secrets.token_hex(32)
        store=MagicMock()
        store.submit=AsyncMock(side_effect=Transient("sensitive connection details"))
        store.get=AsyncMock(side_effect=Transient("sensitive connection details"))
        c=TestClient(create_app(store,"v",{token:"t1"},(Transient,)))
        h={"Authorization":"Bearer "+token,"Idempotency-Key":"sample"}
        r=c.post("/predictions",json=local_ticket().model_dump(),headers=h)
        self.assertEqual(r.status_code,503)
        self.assertEqual(r.json(),{"detail":"Database unavailable"})
        r=c.get("/predictions/test",headers=h)
        self.assertEqual(r.status_code,503)
        self.assertEqual(r.json(),{"detail":"Database unavailable"})
        self.assertEqual(c.get("/health/ready").status_code,503)
        # Incorrect tenant cannot trigger any backend access.
        calls=store.submit.await_count
        self.assertEqual(c.post("/predictions",json={**local_ticket().model_dump(),"tenant_id":"t2"},headers=h).status_code,403)
        self.assertEqual(store.submit.await_count,calls)
