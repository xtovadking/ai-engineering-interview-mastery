import unittest,tempfile
class ResumeTests(unittest.TestCase):
    def test_reopen(self):
        from eaep.agents.graph_demo import run
        with tempfile.TemporaryDirectory() as d:
            first,last=run(d+"/graph.sqlite")
            self.assertEqual(first["phase"],"awaiting_review")
            self.assertEqual(last["phase"],"staged_for_review")

    def test_process_restart_and_revoked_approval(self):
        import subprocess,sys,json
        from pathlib import Path
        from eaep.agents.graph import WorkflowContext,build_graph
        from eaep.generation.demo import local_ticket
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.types import Command
        state=dict(call_id="wf-restart/stage-escalation",tenant_id="t1",ticket_id="T-10003",reason="unresolved_incident")
        cfg={"configurable":{"thread_id":"wf-restart"}}
        script="""import sys,json
from eaep.agents.graph import WorkflowContext,build_graph
from eaep.generation.demo import local_ticket
from langgraph.checkpoint.sqlite import SqliteSaver
with SqliteSaver.from_conn_string(sys.argv[1]) as saver:
    state=build_graph(saver).invoke(json.loads(sys.argv[2]),json.loads(sys.argv[3]),context=WorkflowContext(local_ticket(),"reviewer",True))
    print(state["phase"])
"""
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/"checkpoint.sqlite")
            out=subprocess.check_output([sys.executable,"-c",script,path,json.dumps(state),json.dumps(cfg)],text=True)
            self.assertEqual(out.strip(),"awaiting_review")
            with SqliteSaver.from_conn_string(path) as saver:
                graph=build_graph(saver)
                with self.assertRaises(PermissionError):
                    graph.invoke(Command(resume={**state,"approved":True}),cfg,context=WorkflowContext(local_ticket(),"reviewer",False))
            with SqliteSaver.from_conn_string(path) as saver:
                graph=build_graph(saver)
                result=graph.invoke(Command(resume={**state,"approved":True}),cfg,context=WorkflowContext(local_ticket(),"reviewer",True))
                self.assertEqual(result["phase"],"staged_for_review")
