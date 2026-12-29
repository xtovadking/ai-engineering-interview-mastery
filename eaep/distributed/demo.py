import asyncio,json,tempfile
from eaep.distributed.jobs import SQLiteStore,make_job,public_job
from eaep.distributed.cache import MemoryCache
from eaep.distributed.worker import work_once
from eaep.generation.demo import local_ticket
from eaep.ops.release import trusted_ml_candidate
from eaep.ml.predict import score_ticket
async def demo():
    report,bundle=trusted_ml_candidate()
    with tempfile.TemporaryDirectory() as d:
        store=SQLiteStore(d+"/jobs.sqlite");cache=MemoryCache()
        j=make_job(local_ticket(),"demo",report["artifact_sha256"]);a=await store.submit(j);b=await store.submit(j)
        assert a["job_id"]==b["job_id"]
        await work_once(store,cache,lambda t:score_ticket(t,bundle),j["release_id"],report["model_version"],report["threshold"])
        return public_job(await store.get("t1",a["job_id"]))
if __name__=="__main__":print(json.dumps(asyncio.run(demo()),indent=2))
