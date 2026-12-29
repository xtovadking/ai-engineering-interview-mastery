"""Native teaching adapter; trusted internal API/worker role only.
Tenant-facing reads scoped at API and SQL; no direct database access to callers."""
import asyncio,json,uuid
from eaep.distributed.jobs import Conflict,QueueFull
class PostgresStore:
    def __init__(self,dsn,max_pending=100,max_attempts=3,lease_seconds=30):
        self.dsn=dsn;self.max_pending=max_pending;self.max_attempts=max_attempts;self.lease_seconds=lease_seconds
    def connect(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self.dsn,row_factory=dict_row,connect_timeout=3)
    def _submit(self,j):
        with self.connect() as db:
            # Serializes quota/idempotency decisions for one tenant within transaction.
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",(j["tenant_id"],))
            old=db.execute("SELECT * FROM prediction_jobs WHERE tenant_id=%s AND idempotency_key=%s",(j["tenant_id"],j["key"])).fetchone()
            if old:
                if (old["fingerprint"],old["release_id"])!=(j["fingerprint"],j["release_id"]):raise Conflict()
                return old
            if db.execute("SELECT count(*) AS n FROM prediction_jobs WHERE tenant_id=%s AND state IN ('queued','running')",(j["tenant_id"],)).fetchone()["n"]>=self.max_pending:raise QueueFull()
            return db.execute("INSERT INTO prediction_jobs(job_id,tenant_id,idempotency_key,release_id,payload,fingerprint) VALUES(%s,%s,%s,%s,%s,%s) RETURNING *",tuple(j[k] for k in ("job_id","tenant_id","key","release_id","payload","fingerprint"))).fetchone()
    async def submit(self,job):return await asyncio.to_thread(self._submit,job)
    def _get(self,tenant,job_id):
        with self.connect() as db:return db.execute("SELECT * FROM prediction_jobs WHERE tenant_id=%s AND job_id=%s",(tenant,job_id)).fetchone()
    async def get(self,tenant,job_id):return await asyncio.to_thread(self._get,tenant,job_id)
    def _claim(self,release):
        with self.connect() as db:
            db.execute("UPDATE prediction_jobs SET state='failed',lease_token=NULL WHERE release_id=%s AND state='running' AND lease_until<=EXTRACT(EPOCH FROM clock_timestamp()) AND attempts>=%s",(release,self.max_attempts))
            return db.execute("""WITH next_job AS (
              SELECT job_id FROM prediction_jobs WHERE release_id=%s AND attempts<%s
              AND (state='queued' OR (state='running' AND lease_until<=EXTRACT(EPOCH FROM clock_timestamp())))
              ORDER BY created_at,job_id LIMIT 1 FOR UPDATE SKIP LOCKED)
              UPDATE prediction_jobs j SET state='running',attempts=j.attempts+1,lease_token=%s,
              lease_until=EXTRACT(EPOCH FROM clock_timestamp())+%s FROM next_job
              WHERE j.job_id=next_job.job_id RETURNING j.*""",(release,self.max_attempts,str(uuid.uuid4()),self.lease_seconds)).fetchone()
    async def claim(self,release):return await asyncio.to_thread(self._claim,release)
    def _finish(self,j,result,error):
        with self.connect() as db:
            target="complete" if not error else ("failed" if j["attempts"]>=self.max_attempts else "queued")
            return db.execute("""UPDATE prediction_jobs SET state=%s,result=%s::jsonb,lease_token=NULL,lease_until=NULL
                WHERE job_id=%s AND tenant_id=%s AND release_id=%s AND state='running' AND lease_token=%s AND lease_until>EXTRACT(EPOCH FROM clock_timestamp())""",(target,json.dumps(result) if not error else None,j["job_id"],j["tenant_id"],j["release_id"],j["lease_token"])).rowcount==1
    async def complete(self,j,result):return await asyncio.to_thread(self._finish,j,result,False)
    async def fail(self,j):return await asyncio.to_thread(self._finish,j,None,True)
