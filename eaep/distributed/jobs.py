"""Reference persistent SQLite queue. Native adapter shares identity and lease semantics."""
from hashlib import sha256
import json,sqlite3,uuid,time,asyncio
from contextlib import closing
class Conflict(Exception):pass
class QueueFull(Exception):pass
def make_job(ticket,key,release_id):
    if not isinstance(key,str) or not 1<=len(key)<=128 or not release_id:raise ValueError("Invalid job identity")
    payload=json.dumps(ticket.model_dump(mode="json"),sort_keys=True,separators=(",",":"))
    return dict(job_id=str(uuid.uuid4()),tenant_id=ticket.tenant_id,key=key,release_id=release_id,payload=payload,fingerprint=sha256(payload.encode()).hexdigest())
def public_job(row):
    result={k:row[k] for k in ("job_id","state","release_id","attempts")}
    if row["state"]=="complete":result["result"]=json.loads(row["result"]) if isinstance(row["result"],str) else row["result"]
    return result
class SQLiteStore:
    def __init__(self,path,max_pending=100,max_attempts=3,lease_seconds=30):
        self.path=str(path);self.max_pending=max_pending;self.max_attempts=max_attempts;self.lease_seconds=lease_seconds
        with closing(self.connect()) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS prediction_jobs(job_id TEXT PRIMARY KEY,tenant_id TEXT NOT NULL,idempotency_key TEXT NOT NULL,release_id TEXT NOT NULL,payload TEXT NOT NULL,fingerprint TEXT NOT NULL,state TEXT NOT NULL DEFAULT 'queued',attempts INTEGER NOT NULL DEFAULT 0,created_at REAL NOT NULL,lease_token TEXT,lease_until REAL,result TEXT,UNIQUE(tenant_id,idempotency_key))""")
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10);db.row_factory=sqlite3.Row;return db
    def _submit(self,job):
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM prediction_jobs WHERE tenant_id=? AND idempotency_key=?",(job["tenant_id"],job["key"])).fetchone()
            if old:
                if (old["fingerprint"],old["release_id"])!=(job["fingerprint"],job["release_id"]):raise Conflict()
                return dict(old)
            if db.execute("SELECT count(*) FROM prediction_jobs WHERE tenant_id=? AND state IN ('queued','running')",(job["tenant_id"],)).fetchone()[0]>=self.max_pending:raise QueueFull()
            db.execute("INSERT INTO prediction_jobs(job_id,tenant_id,idempotency_key,release_id,payload,fingerprint,created_at) VALUES(?,?,?,?,?,?,?)",(*(job[k] for k in ("job_id","tenant_id","key","release_id","payload","fingerprint")),time.time()))
            return dict(db.execute("SELECT * FROM prediction_jobs WHERE job_id=?",(job["job_id"],)).fetchone())
    async def submit(self,job):return await asyncio.to_thread(self._submit,job)
    def _get(self,tenant,job_id):
        with closing(self.connect()) as db:
            row=db.execute("SELECT * FROM prediction_jobs WHERE tenant_id=? AND job_id=?",(tenant,job_id)).fetchone()
            return dict(row) if row else None
    async def get(self,tenant,job_id):return await asyncio.to_thread(self._get,tenant,job_id)
    def _claim(self,release):
        now=time.time();token=str(uuid.uuid4())
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE prediction_jobs SET state='failed',lease_token=NULL WHERE release_id=? AND state='running' AND lease_until<=? AND attempts>=?",(release,now,self.max_attempts))
            row=db.execute("SELECT job_id FROM prediction_jobs WHERE release_id=? AND attempts<? AND (state='queued' OR (state='running' AND lease_until<=?)) ORDER BY created_at,job_id LIMIT 1",(release,self.max_attempts,now)).fetchone()
            if not row:return None
            db.execute("UPDATE prediction_jobs SET state='running',attempts=attempts+1,lease_token=?,lease_until=? WHERE job_id=?",(token,now+self.lease_seconds,row[0]))
            return dict(db.execute("SELECT * FROM prediction_jobs WHERE job_id=?",(row[0],)).fetchone())
    async def claim(self,release):return await asyncio.to_thread(self._claim,release)
    def _finish(self,job,result,error):
        with closing(self.connect()) as db,db:
            target="complete" if not error else ("failed" if job["attempts"]>=self.max_attempts else "queued")
            return db.execute("UPDATE prediction_jobs SET state=?,result=?,lease_token=NULL,lease_until=NULL WHERE job_id=? AND tenant_id=? AND release_id=? AND state='running' AND lease_token=? AND lease_until>?",(target,json.dumps(result) if not error else None,job["job_id"],job["tenant_id"],job["release_id"],job["lease_token"],time.time())).rowcount==1
    async def complete(self,job,result):return await asyncio.to_thread(self._finish,job,result,False)
    async def fail(self,job):return await asyncio.to_thread(self._finish,job,None,True)
