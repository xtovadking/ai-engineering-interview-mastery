import asyncio,hashlib,json
from eaep.contracts import TicketInput
from eaep.ml.predict import TicketPrediction
def validate_prediction(prediction,ticket,model_version,threshold=.4):
    r=TicketPrediction.model_validate(prediction)
    if (r.tenant_id,r.ticket_id,r.model_version)!=(ticket.tenant_id,ticket.ticket_id,model_version) or r.predicted_urgent!=(r.urgency_probability>=threshold):raise ValueError("Prediction mismatch")
    return r
async def work_once(store,cache,predictor,release_id,model_version,threshold=.4):
    j=await store.claim(release_id)
    if j is None:return "empty"
    try:
        t=TicketInput.model_validate_json(j["payload"])
        key="eaep:"+hashlib.sha256(json.dumps([j["tenant_id"],j["release_id"],j["fingerprint"]]).encode()).hexdigest()
        result=None
        try:
            cached=await cache.get(key)
            if cached:result=validate_prediction(json.loads(cached),t,model_version,threshold)
        except Exception:pass # Cache is explicitly nonauthoritative.
        if result is None:
            result=validate_prediction(await asyncio.to_thread(predictor,t),t,model_version,threshold)
            try:await cache.put(key,result.model_dump_json())
            except Exception:pass
        return "complete" if await store.complete(j,result.model_dump(mode="json")) else "stale_lease"
    except Exception:
        await store.fail(j);return "failed_attempt"
async def serve(store, cache, predictor, release, version, threshold,
                retryable_errors=(), sleep=asyncio.sleep):
    """Retry transient connection failures; unexpected failures remain visible."""
    import logging
    log = logging.getLogger(__name__)
    delay = .2
    try:
        while True:
            try:
                outcome = await work_once(store, cache, predictor, release,
                                          version, threshold)
            except retryable_errors as exc:
                # No exception message or connection string in the log.
                log.warning("Worker database unavailable (%s); retry in %.1fs",
                            type(exc).__name__, delay)
                await sleep(delay)
                delay = min(delay * 2, 5.0)
                continue
            delay = .2
            if outcome == "empty":
                await sleep(.2)
    finally:
        await cache.close()


async def main():
    import os
    from eaep.distributed.service_entry import dependencies
    store,cache,predictor,release,version,threshold=dependencies()
    retryable = ()
    if "EAEP_DATABASE_URL" in os.environ:
        from psycopg import OperationalError
        retryable = (OperationalError,)
    await serve(store,cache,predictor,release,version,threshold,retryable)

if __name__=="__main__":asyncio.run(main())
