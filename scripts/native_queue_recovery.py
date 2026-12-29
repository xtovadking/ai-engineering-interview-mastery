"""Manual Docker Compose smoke/recovery. Only run in a NEW disposable lab.
Reads auth from generated .env; never prints secrets. Fails closed.
"""
import json,os,subprocess,time,uuid
from pathlib import Path
import httpx
from eaep.generation.demo import local_ticket

def compose(*args):
    subprocess.run(["docker","compose",*args],check=True)
def wait_ready(c):
    for _ in range(120):
        try:
            if c.get("/health/ready").status_code==200:return
        except httpx.TransportError:pass
        time.sleep(.5)
    raise RuntimeError("Readiness failed")
def wait_completed(c,token,job):
    for _ in range(120):
        response=c.get("/predictions/"+job,headers={"Authorization":"Bearer "+token})
        response.raise_for_status();r=response.json()
        if r["state"]=="complete":return r
        if r["state"]=="failed":raise RuntimeError("Prediction failed")
        time.sleep(.5)
    raise RuntimeError("Completion timeout")
def run():
    if os.getenv("EAEP_NATIVE_TEST")!="1":raise SystemExit("Set EAEP_NATIVE_TEST=1 only for a disposable lab")
    token=next(line.split("=",1)[1] for line in Path(".env").read_text().splitlines() if line.startswith("EAEP_LAB_TOKEN="))
    with httpx.Client(base_url="http://127.0.0.1:8000",timeout=4,trust_env=False) as c:
        wait_ready(c)
        ticket=local_ticket()
        def submit(t,key=None):
            headers={"Authorization":"Bearer "+token,"Idempotency-Key":key or uuid.uuid4().hex}
            r=c.post("/predictions",json=t.model_dump(),headers=headers);r.raise_for_status();job=r.json()["job_id"]
            replay=c.post("/predictions",json=t.model_dump(),headers=headers);replay.raise_for_status();assert replay.json()["job_id"]==job
            conflict=c.post("/predictions",json=t.model_copy(update={"retries":t.retries+1}).model_dump(),headers=headers)
            assert conflict.status_code==409
            return job
        before=wait_completed(c,token,submit(ticket))
        compose("stop","redis")
        try:
            fallback=wait_completed(c,token,submit(ticket.model_copy(update={"retries":ticket.retries+1})))
            assert fallback["result"]["tenant_id"]==ticket.tenant_id
        finally:compose("start","redis")
        compose("stop","worker")
        try:
            queued_id=submit(ticket)
            queued=c.get("/predictions/"+queued_id,headers={"Authorization":"Bearer "+token});queued.raise_for_status();assert queued.json()["state"]=="queued"
        finally:compose("start","worker")
        recovered=wait_completed(c,token,queued_id)
        assert recovered["result"]==before["result"]
        outage_key=uuid.uuid4().hex
        compose("stop","postgres")
        try:
            # Keep the DB unavailable long enough for a polling worker to observe it.
            time.sleep(3)
            h={"Authorization":"Bearer "+token,"Idempotency-Key":outage_key}
            unavailable=c.post("/predictions",json=ticket.model_dump(),headers=h)
            assert unavailable.status_code==503
            assert unavailable.json()=={"detail":"Database unavailable"}
            assert c.get("/predictions/"+queued_id,headers=h).status_code==503
        finally:
            compose("start","postgres")
        wait_ready(c)
        restored=wait_completed(c,token,queued_id)
        assert restored==recovered
        after=wait_completed(c,token,submit(ticket,outage_key))
        assert after["result"]==before["result"] and after["job_id"]!=before["job_id"]
        denied=c.post("/predictions",json=ticket.model_copy(update={"tenant_id":"t2"}).model_dump(),headers={"Authorization":"Bearer "+token,"Idempotency-Key":uuid.uuid4().hex})
        assert denied.status_code==403
        return {"redis_stopped_fallback":True,"stopped_worker_pending_recovered":True,"database_restart_preserved_result":True,"database_outage_http_503_and_same_key_replay":True,"new_work_after_database_restart":True,"duplicate_admission_conflict_validated":True,"scope_denied":True,"production_approved":False}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
