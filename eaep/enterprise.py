"""Opt-in cross-profile enterprise acceptance runner. No production authorization."""
import asyncio,json,os,sys,tempfile
from pathlib import Path
async def acceptance(uri):
    import psycopg
    from mcp import Client
    from eaep.mcp.client import local_stdio,read_ticket
    from eaep.agents.mcp_tool import inspect_via_sdk
    from eaep.retrieval.minilm import MiniLMEmbedder
    from eaep.retrieval.native import seed,native_rag
    from eaep.rag.release import AuthorizedScope
    from eaep.rag.fixture import load_fixture_release,reviewed_rag_gate,support_fixture
    from eaep.generation.demo import local_ticket
    from eaep.generation.routing import Route
    from eaep.agents.graph import WorkflowContext
    from eaep.agents.postgres_graph import run
    from eaep.agents.orchestration import stage_approved
    from eaep.agents.effects import PostgresEffectLedger
    from eaep.agents.contracts import ReviewDecision
    from eaep.ops.governed_release import rehearse
    from eaep.ops.telemetry import Telemetry
    from eaep.distributed.service_entry import dependencies
    from eaep.distributed.jobs import make_job
    from eaep.distributed.worker import work_once
    from uuid import uuid4
    telemetry=Telemetry();t=local_ticket();store,cache,predictor,release_id,version,threshold=dependencies()
    results={"production_approved":False}
    with telemetry.monitor_stage("admission",release_id):
        job=await store.submit(make_job(t,uuid4().hex,release_id))
    with telemetry.monitor_stage("worker",release_id):
        # Let a running container worker claim it or process it in the host worker.
        for _ in range(100):
            await work_once(store,cache,predictor,release_id,version,threshold)
            row=await store.get(t.tenant_id,job["job_id"])
            if row["state"]=="complete":break
            await asyncio.sleep(.1)
        if row["state"]!="complete":raise RuntimeError("Native prediction not completed")
    await cache.close();results["prediction"]="complete"
    e=MiniLMEmbedder();release=load_fixture_release(e.model_id)
    with telemetry.monitor_stage("retrieval"):
        with psycopg.connect(os.environ["EAEP_DATABASE_URL"],autocommit=True) as db:
            seed(db,e)
            generated=native_rag(db,t,AuthorizedScope(t.tenant_id,t.ticket_id,frozenset({"policy-01"})),release,e,[Route(support_fixture(),1000,400)],reviewed_rag_gate)
        if generated.audit.outcome!="validated_draft":raise RuntimeError("Native RAG failed")
    results["rag"]=generated.audit.outcome
    with telemetry.monitor_stage("tool"):
        view=await inspect_via_sdk(t,local_stdio())
        if view.status!=t.status:raise ValueError("MCP observation mismatch")
        workflow="wf-"+uuid4().hex
        initial,final=await asyncio.to_thread(run,os.environ["EAEP_CHECKPOINT_DSN"],workflow)
        if final["phase"]!="staged_for_review":raise ValueError("Graph resume failed")
        state={k:final[k] for k in ("call_id","tenant_id","ticket_id","reason")}
        decision=ReviewDecision(**state,approved=True);ctx=WorkflowContext(t,"reviewer",True)
        ledger=PostgresEffectLedger(os.environ["EAEP_DATABASE_URL"])
        first=stage_approved(state,ctx,decision,ledger,workflow)
        second=stage_approved(state,ctx,decision,PostgresEffectLedger(os.environ["EAEP_DATABASE_URL"]),workflow)
        if first[1]!="created" or second[1]!="existing":raise ValueError("Effect replay mismatch")
    results["tool_recovery"]="staged_once"
    with telemetry.monitor_stage("validation"):
        result=await asyncio.to_thread(rehearse,uri)
        if not result["good"]["activated"] or result["rejected"]["activated"] or not result["active_preserved"] or not result["rollback"]["activated"]:raise ValueError("Release gate failed")
    results["ops"]="fixture_release_and_rollback"
    results["spans"]=len(telemetry.exporter.get_finished_spans())
    Path("reports/enterprise_acceptance.json").write_text(json.dumps(results,indent=2));return results
if __name__=="__main__":
    if os.getenv("EAEP_NATIVE_TEST")!="1":raise SystemExit("Set EAEP_NATIVE_TEST=1 only for disposable lab")
    print(json.dumps(asyncio.run(acceptance(sys.argv[1])),indent=2))
