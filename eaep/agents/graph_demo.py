from eaep.agents.graph import WorkflowContext,build_graph
from eaep.generation.demo import local_ticket
def run(path):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command
    state=dict(call_id="wf-001/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
    ctx=WorkflowContext(local_ticket(),"reviewer",True)
    cfg={"configurable":{"thread_id":"wf-001"}}
    with SqliteSaver.from_conn_string(path) as saver:
        graph=build_graph(saver);first=graph.invoke(state,cfg,context=ctx)
    with SqliteSaver.from_conn_string(path) as saver:
        graph=build_graph(saver);last=graph.invoke(Command(resume={**state,"approved":True}),cfg,context=ctx)
    return first,last
if __name__=="__main__":
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        first,last=run(d+"/graph.sqlite");print("Initial phase:",first["phase"]);print("Resumed phase:",last["phase"]);print("Proposal ID:",last["proposal_id"]);print("Original ticket status:",local_ticket().status)
