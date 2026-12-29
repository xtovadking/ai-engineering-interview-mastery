"""Single trusted writer, fixture gate. Real production authorization always false."""
import hashlib,json,os,tempfile
from pathlib import Path
from eaep.ops.release import llm_release_manifest,digest
from eaep.generation.demo import local_ticket
from eaep.generation.routing import Route
from eaep.rag.fixture import load_fixture_release,reviewed_rag_gate,support_fixture
from eaep.security.policy import Principal,secure_generate,call_read_tool
from eaep.evaluation.golden import load_golden,structural_pass
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def build_release_identity(registered_model,knowledge_snapshot_id,runtime_checksums,token_budget):
    manifest={"schema_version":1,"scope":"synthetic_local_only","ml_registry":registered_model,"generation_manifest":llm_release_manifest(),"knowledge_snapshot_id":knowledge_snapshot_id,"runtime_sha256":runtime_checksums,"token_budget":token_budget,"production_approved":False}
    return {**manifest,"release_id":fingerprint(manifest)}
def assess_candidate(candidate,model=None,telemetry=None):
    from contextlib import nullcontext
    fields={k:v for k,v in candidate.items() if k!="release_id"}
    release=load_fixture_release("local-fixture-no-vector-index")
    t=local_ticket();principal=Principal("reviewer",t.tenant_id,frozenset({t.ticket_id}),frozenset({"policy-01"}),frozenset({"read_ticket"}))
    checks={"identity":fingerprint(fields)==candidate.get("release_id"),"not_production":candidate.get("production_approved") is False,"knowledge":candidate.get("knowledge_snapshot_id")==release.release_id,"generation":candidate.get("generation_manifest")==llm_release_manifest(),"runtime":bool(candidate.get("runtime_sha256")) and all(Path(p).is_file() and digest(p)==h for p,h in candidate["runtime_sha256"].items()),"golden":all(structural_pass(r)==r["expected_structural_pass"] for r in load_golden()),"budget":type(candidate.get("token_budget")) is int and candidate["token_budget"]>=480}
    provider=support_fixture()
    # Explicit cost threshold prevents even calling provider on rejected budget.
    with (telemetry.monitor_stage("generation",candidate["release_id"]) if telemetry and checks["identity"] else nullcontext()):
        if checks["budget"]:
            result=secure_generate(principal,t,release,[Route(provider,1000,400)],verify_draft=reviewed_rag_gate,token_budget=candidate["token_budget"])
            checks["authorized_fixture"]=result.audit.outcome=="validated_draft"
        else:checks["authorized_fixture"]=False
    try:call_read_tool(principal,t,"approve_refund","{}")
    except PermissionError:checks["tool_policy"]=True
    else:checks["tool_policy"]=False
    # If registry version provided, require real fixture reload by caller.
    checks["registry"]=False
    if model is not None and candidate["ml_registry"].get("version") and candidate["ml_registry"].get("uri")==f'models:/{candidate["ml_registry"].get("name")}/{candidate["ml_registry"].get("version")}':
        import numpy as np,pandas as pd
        from eaep.ops.release import trusted_ml_candidate
        report,bundle=trusted_ml_candidate()
        sample=pd.DataFrame([{"text":"Cannot access account","age_hours":2.0,"retries":1}])
        checks["registry"]=candidate["ml_registry"].get("artifact_sha256")==report["artifact_sha256"] and bool(np.allclose(model.predict_proba(sample),bundle["model"].predict_proba(sample)))
    return {"fixture_gate_passed":all(checks.values()),"checks":checks,"provider_calls":provider.calls,"production_approved":False}
class Controller:
    def __init__(self,path,model,telemetry=None):self.path=Path(path);self.model=model;self.telemetry=telemetry
    def state(self):return json.loads(self.path.read_text()) if self.path.exists() else {"active":None,"history":[]}
    def _write(self,state):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w",dir=self.path.parent,delete=False) as f:
            json.dump(state,f);f.flush();os.fsync(f.fileno());name=f.name
        os.replace(name,self.path)
    def activate(self,candidate):
        evidence=assess_candidate(candidate,self.model,self.telemetry)
        if not evidence["fixture_gate_passed"]:return {"activated":False,**evidence}
        state=self.state();state["active"]=candidate["release_id"];state["history"].append(candidate);self._write(state)
        return {"activated":True,**evidence}
    def rollback(self,release_id):
        matches=[x for x in self.state()["history"] if x["release_id"]==release_id]
        if not matches:raise ValueError("Unknown release")
        return self.activate(matches[-1])
def rehearse(tracking_uri):
    import mlflow,mlflow.sklearn
    from eaep.ops.telemetry import Telemetry
    mlflow.set_tracking_uri(tracking_uri);reg=json.loads(Path("reports/mlflow_registry.json").read_text())
    model=mlflow.sklearn.load_model(reg["uri"])
    release=load_fixture_release("local-fixture-no-vector-index")
    runtime={p:digest(p) for p in ("eaep/security/policy.py","eaep/generation/service.py","eaep/rag/release.py")}
    c=Controller("artifacts/releases/active.json",model,Telemetry())
    good=build_release_identity(reg,release.release_id,runtime,960);bad=build_release_identity(reg,release.release_id,runtime,100)
    a=c.activate(good);b=c.activate(bad);preserved=c.state()["active"]==good["release_id"];rollback=c.rollback(good["release_id"])
    result={"good":a,"rejected":b,"active_preserved":preserved,"rollback":rollback,"production_approved":False}
    Path("reports/governed_release_rehearsal.json").write_text(json.dumps(result,indent=2));return result
if __name__=="__main__":
    import sys
    print(json.dumps(rehearse(sys.argv[1]),indent=2))
