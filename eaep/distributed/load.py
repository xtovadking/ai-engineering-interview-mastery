"""Measured local concurrent SQLite queue lab. No production/network throughput implied."""
import asyncio,time,json,tempfile,statistics,math
from pathlib import Path
from eaep.distributed.jobs import SQLiteStore,make_job
from eaep.distributed.cache import MemoryCache
from eaep.distributed.worker import work_once
from eaep.generation.demo import local_ticket
from eaep.ops.release import trusted_ml_candidate
from eaep.ml.predict import score_ticket
def summary(values):
    return {"p50_ms":statistics.median(values),"p95_ms":sorted(values)[math.ceil(.95*len(values))-1]}
async def run(n=60,num_workers=1,clients=8):
    report,bundle=trusted_ml_candidate();release=report["artifact_sha256"]
    with tempfile.TemporaryDirectory() as d:
        store=SQLiteStore(d+"/jobs.sqlite");cache=MemoryCache();admission=[];completion=[];ids=set();errors=0
        semaphore=asyncio.Semaphore(clients);done=asyncio.Event()
        async def worker():
            while not done.is_set():
                if await work_once(store,cache,lambda t:score_ticket(t,bundle),release,report["model_version"],report["threshold"])=="empty":await asyncio.sleep(.005)
        async def client(i):
            nonlocal errors
            async with semaphore:
                ticket=local_ticket().model_copy(update={"ticket_id":f"LOAD-{i:03}"})
                start=time.perf_counter()
                j=await store.submit(make_job(ticket,f"load-{i}",release));ids.add(j["job_id"]);admission.append((time.perf_counter()-start)*1000)
                while time.perf_counter()-start<30:
                    row=await store.get(ticket.tenant_id,j["job_id"])
                    if row["state"]=="complete":completion.append((time.perf_counter()-start)*1000);return
                    if row["state"]=="failed":break
                    await asyncio.sleep(.005)
                errors+=1
        workers=[asyncio.create_task(worker()) for _ in range(num_workers)];start=time.perf_counter()
        try:await asyncio.gather(*(client(i) for i in range(n)))
        finally:done.set();await asyncio.gather(*workers)
        elapsed=time.perf_counter()-start
        return {"scope":"SQLite and in-memory cache; local async tasks not HTTP or native services","workers":num_workers,"clients":clients,"submitted":n,"distinct_jobs":len(ids),"completed":len(completion),"errors":errors,"elapsed_seconds":elapsed,"admission":summary(admission),"completion":summary(completion) if completion else None,"throughput_per_second":len(completion)/elapsed}
async def compare():return {"one_worker":await run(num_workers=1),"two_workers":await run(num_workers=2),"production_approved":False}
if __name__=="__main__":
    r=asyncio.run(compare());Path("reports/load.json").write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
