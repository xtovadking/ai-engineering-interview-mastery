from typing import Annotated
import hmac
from fastapi import FastAPI,Header,HTTPException
from eaep.contracts import TicketInput
from eaep.distributed.jobs import make_job,public_job,Conflict,QueueFull
def create_app(store,release_id,tokens,temporary_errors=()):
    if not tokens or any(len(t)<32 or not t.isascii() or not tenant for t,tenant in tokens.items()):raise ValueError("Missing lab auth configuration")
    app=FastAPI()
    def tenant_for(authorization):
        if not authorization or not authorization.startswith("Bearer "):raise HTTPException(401,"Authorization required")
        key=authorization.removeprefix("Bearer ")
        if not key.isascii():raise HTTPException(401,"Unauthorized")
        for token,tenant in tokens.items():
            if hmac.compare_digest(token,key):return tenant
        raise HTTPException(401,"Unauthorized")
    @app.get("/health/live")
    def live():return {"status":"live"}
    @app.get("/health/ready")
    async def ready():
        try:await store.get("__health__","__health__")
        except Exception:raise HTTPException(503,"Database unavailable")
        return {"status":"ready"}
    @app.post("/predictions",status_code=202)
    async def enqueue(ticket:TicketInput,key:Annotated[str,Header(alias="Idempotency-Key")],authorization:Annotated[str|None,Header()]=None):
        tenant=tenant_for(authorization)
        if ticket.tenant_id!=tenant:raise HTTPException(403,"Ticket scope mismatch")
        if ticket.status=="closed" or len(ticket.text)>1000:raise HTTPException(422,"Ticket outside prediction policy")
        try:row=await store.submit(make_job(ticket,key,release_id))
        except Conflict:raise HTTPException(409,"Idempotency conflict")
        except QueueFull:raise HTTPException(429,"Tenant queue full")
        except ValueError:raise HTTPException(422,"Invalid request")
        except temporary_errors:raise HTTPException(503,"Database unavailable") from None
        return public_job(row)
    @app.get("/predictions/{job_id}")
    async def result(job_id:str,authorization:Annotated[str|None,Header()]=None):
        tenant=tenant_for(authorization)
        try:row=await store.get(tenant,job_id)
        except temporary_errors:raise HTTPException(503,"Database unavailable") from None
        if row is None:raise HTTPException(404,"Not found")
        return public_job(row)
    return app
