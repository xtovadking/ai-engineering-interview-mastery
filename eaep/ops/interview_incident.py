import numpy as np
from eaep.generation.demo import local_ticket
from eaep.generation.routing import Route
from eaep.rag.fixture import load_fixture_release,reviewed_rag_gate,support_fixture
from eaep.rag.pipeline import run_rag
from eaep.rag.release import AuthorizedScope
class FixtureEncoder:
    def __init__(self,model_id):self.model_id=model_id
    def encode(self,texts):return np.asarray([[1.,0.] for _ in texts],dtype=np.float32)
def rehearse():
    release=load_fixture_release("interview-encoder-v1");t=local_ticket();scope=AuthorizedScope(t.tenant_id,t.ticket_id,frozenset(["policy-01"]));results={}
    for stage,mid in (("baseline","interview-encoder-v1"),("incompatible_candidate","interview-encoder-v2"),("restored","interview-encoder-v1")):
        p=support_fixture();r=run_rag(t,scope,release,FixtureEncoder(mid),[Route(p,1000,400)],verify_draft=reviewed_rag_gate)
        results[stage]={"retrieval_status":r.retrieval.status,"response_status":r.generation.response.status,"provider_calls":p.calls}
    return results
if __name__=="__main__":
    import json;print(json.dumps(rehearse(),indent=2))
