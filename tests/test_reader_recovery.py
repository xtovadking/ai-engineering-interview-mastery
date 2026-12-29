"""Disposable subprocess recovery with persisted queue and actual model output."""
import asyncio,json,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from eaep.distributed.jobs import SQLiteStore,make_job
from eaep.distributed.cache import MemoryCache
from eaep.distributed.worker import work_once,serve
from eaep.generation.demo import local_ticket
from eaep.ops.release import trusted_ml_candidate
from eaep.ml.predict import score_ticket
class ReaderRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_killed_claimant_and_replay(self):
        report,bundle=trusted_ml_candidate()
        release=report["artifact_sha256"];ticket=local_ticket()
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/"jobs.sqlite")
            store=SQLiteStore(path,lease_seconds=.25)
            job=make_job(ticket,"reader-recovery",release)
            submitted=await store.submit(job)
            code="""import asyncio,json,sys,time
from eaep.distributed.jobs import SQLiteStore
store=SQLiteStore(sys.argv[1],lease_seconds=.25)
print(json.dumps(asyncio.run(store.claim(sys.argv[2]))),flush=True)
time.sleep(60)
"""
            claimant=subprocess.Popen([sys.executable,"-c",code,path,release],stdout=subprocess.PIPE,text=True)
            try:
                old=json.loads(await asyncio.wait_for(asyncio.to_thread(claimant.stdout.readline),10))
                self.assertEqual(old["job_id"],submitted["job_id"])
            finally:
                claimant.kill();claimant.wait(timeout=10);claimant.stdout.close()
            await asyncio.sleep(.35)
            new=SQLiteStore(path,lease_seconds=5)
            cache=MemoryCache()
            self.assertEqual(await work_once(new,cache,lambda t:score_ticket(t,bundle),release,report["model_version"],report["threshold"]),"complete")
            result=await new.get(ticket.tenant_id,job["job_id"])
            self.assertEqual(result["attempts"],2)
            self.assertEqual(json.loads(result["result"]),score_ticket(ticket,bundle).model_dump(mode="json") if hasattr(score_ticket(ticket,bundle),"model_dump") else score_ticket(ticket,bundle))
            self.assertFalse(await new.complete(old,{"invalid":"stale"}))
            self.assertEqual((await new.submit(make_job(ticket,"reader-recovery",release)))["job_id"],job["job_id"])
            self.assertIsNone(await new.get("t2",job["job_id"]))
            self.assertEqual((await new.get(ticket.tenant_id,job["job_id"]))["state"],"complete")

    async def test_transient_worker_retry_and_reset(self):
        from unittest.mock import AsyncMock,patch
        class Transient(Exception):
            pass
        cache=AsyncMock()
        delays=[]
        async def sleep(delay):
            delays.append(delay)
            if len(delays)==3:
                raise asyncio.CancelledError()
        with patch("eaep.distributed.worker.work_once",new=AsyncMock(
            side_effect=[Transient(),Transient(),"empty"])) as once:
            with self.assertRaises(asyncio.CancelledError):
                await serve(None,cache,None,"release","v1",.4,(Transient,),sleep)
        self.assertEqual(delays,[.2,.4,.2])
        self.assertEqual(once.await_count,3)
        cache.close.assert_awaited_once()

    async def test_unexpected_worker_error_not_suppressed(self):
        from unittest.mock import AsyncMock,patch
        cache=AsyncMock()
        with patch("eaep.distributed.worker.work_once",new=AsyncMock(
            side_effect=ValueError("unexpected"))):
            with self.assertRaises(ValueError):
                await serve(None,cache,None,"release","v1",.4,(ConnectionError,))
        cache.close.assert_awaited_once()
