import asyncio,tempfile,json
from pathlib import Path
from eaep.distributed.jobs import SQLiteStore,make_job
from eaep.generation.demo import local_ticket
async def rehearse():
    with tempfile.TemporaryDirectory() as d:
        s=SQLiteStore(d+"/jobs.sqlite",lease_seconds=.05)
        await s.submit(make_job(local_ticket(),"recover","release"))
        a=await s.claim("release");await asyncio.sleep(.08)
        s=SQLiteStore(d+"/jobs.sqlite",lease_seconds=5);b=await s.claim("release")
        assert a["job_id"]==b["job_id"] and a["lease_token"]!=b["lease_token"]
        stale=await s.complete(a,{"test":"stale"});fresh=await s.complete(b,{"test":"fresh"})
        assert not stale and fresh
        return {"old_lease_rejected":not stale,"new_lease_accepted":fresh,"attempts":b["attempts"],"scope":"local SQLite fixture"}
if __name__=="__main__":
    r=asyncio.run(rehearse());Path("reports/distributed_recovery.json").write_text(json.dumps(r,indent=2));print(r)
