import os
from eaep.distributed.api import create_app
from eaep.distributed.jobs import SQLiteStore
from eaep.distributed.postgres import PostgresStore
from eaep.distributed.cache import MemoryCache,RedisCache
from eaep.ops.release import trusted_ml_candidate
from eaep.ml.predict import score_ticket
def dependencies():
    report,bundle=trusted_ml_candidate()
    store=PostgresStore(os.environ["EAEP_DATABASE_URL"]) if "EAEP_DATABASE_URL" in os.environ else SQLiteStore(os.environ.get("EAEP_SQLITE","jobs.sqlite"))
    cache=RedisCache(os.environ["EAEP_REDIS_URL"]) if "EAEP_REDIS_URL" in os.environ else MemoryCache()
    return store,cache,lambda t:score_ticket(t,bundle),report["artifact_sha256"],report["model_version"],report["threshold"]
def app_factory():
    store,_,_,release,_,_=dependencies()
    temporary_errors=()
    if isinstance(store,PostgresStore):
        from psycopg import OperationalError
        temporary_errors=(OperationalError,)
    return create_app(store,release,{os.environ["EAEP_LAB_TOKEN"]:"t1"},temporary_errors)
