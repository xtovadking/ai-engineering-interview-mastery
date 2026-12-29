"""Optional native durable graph. Use dedicated checkpoint DB schema/runtime credentials."""
from eaep.agents.graph import WorkflowContext,build_graph
from eaep.generation.demo import local_ticket
def run(dsn,workflow_id):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.types import Command
    state=dict(call_id=workflow_id+"/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
    ctx=WorkflowContext(local_ticket(),"reviewer",True)
    cfg={"configurable":{"thread_id":workflow_id}}
    with PostgresSaver.from_conn_string(dsn) as saver:
        graph=build_graph(saver);first=graph.invoke(state,cfg,context=ctx)
    with PostgresSaver.from_conn_string(dsn) as saver:
        graph=build_graph(saver);last=graph.invoke(Command(resume={**state,"approved":True}),cfg,context=ctx)
    return first,last
def setup(dsn):
    from langgraph.checkpoint.postgres import PostgresSaver
    with PostgresSaver.from_conn_string(dsn) as saver:saver.setup()
