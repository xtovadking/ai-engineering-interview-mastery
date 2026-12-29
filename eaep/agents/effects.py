"""Local, trusted single-operation staging ledger; no external mutations."""
from hashlib import sha256
import json,sqlite3
from contextlib import closing
class EffectLedger:
    def __init__(self,path):
        self.path=str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS effects(tenant TEXT, workflow TEXT, call_id TEXT, payload TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(tenant,workflow,call_id))")
    def record(self,tenant_id,workflow_id,call_id,payload):
        # Caller must already have verified authenticated approval, scope and current state.
        if not all((tenant_id,workflow_id,call_id)) or any(payload.get(k)!=v for k,v in (("tenant_id",tenant_id),("workflow_id",workflow_id),("call_id",call_id))) or payload.get("action")!="stage_escalation" or payload.get("status")!="staged_for_review":
            raise ValueError("Effect contract mismatch")
        text=json.dumps(payload,sort_keys=True,separators=(",",":")); digest=sha256(text.encode()).hexdigest()
        with closing(sqlite3.connect(self.path,timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT payload,digest FROM effects WHERE tenant=? AND workflow=? AND call_id=?",(tenant_id,workflow_id,call_id)).fetchone()
            if row:
                if row!=(text,digest):raise ValueError("Idempotency conflict")
                return digest,"existing"
            db.execute("INSERT INTO effects VALUES(?,?,?,?,?)",(tenant_id,workflow_id,call_id,text,digest))
            return digest,"created"
    def count(self):
        with closing(sqlite3.connect(self.path)) as db:return db.execute("SELECT count(*) FROM effects").fetchone()[0]

class PostgresEffectLedger:
    """Trusted runtime role, dedicated connection per operation, forced tenant RLS."""
    def __init__(self,dsn):self.dsn=dsn
    def record(self,tenant_id,workflow_id,call_id,payload):
        import psycopg
        if not all((tenant_id,workflow_id,call_id)) or any(payload.get(k)!=v for k,v in (("tenant_id",tenant_id),("workflow_id",workflow_id),("call_id",call_id))) or payload.get("action")!="stage_escalation" or payload.get("status")!="staged_for_review":raise ValueError("Effect contract mismatch")
        text=json.dumps(payload,sort_keys=True,separators=(",",":"));digest=sha256(text.encode()).hexdigest()
        with psycopg.connect(self.dsn) as db:
            db.execute("SELECT set_config('eaep.tenant_id',%s,true)",(tenant_id,))
            inserted=db.execute("INSERT INTO eaep_agent_effects(tenant_id,workflow_id,call_id,payload,payload_sha256) VALUES(%s,%s,%s,%s::jsonb,%s) ON CONFLICT DO NOTHING RETURNING payload_sha256",(tenant_id,workflow_id,call_id,text,digest)).fetchone()
            if inserted:return digest,"created"
            old=db.execute("SELECT payload,payload_sha256 FROM eaep_agent_effects WHERE tenant_id=%s AND workflow_id=%s AND call_id=%s",(tenant_id,workflow_id,call_id)).fetchone()
            if old is None or old[0]!=payload or old[1]!=digest:raise ValueError("Idempotency conflict")
            return digest,"existing"
