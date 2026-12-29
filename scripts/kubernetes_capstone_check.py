"""Disposable kind capstone business-outcome and pod-replacement exercise.

Execute only after applying k8s/capstone.yaml to an isolated cluster with
the documented ephemeral secret. No application/customer data or paid APIs.
"""
import json
import subprocess
import time
from pathlib import Path

NS = "eaep-stability-lab"
CONTEXT = "kind-eaep-stability"
KUBE = ["kubectl", "--context", CONTEXT, "-n", NS]


def kube(*args, input_text=None):
    return subprocess.run(KUBE + list(args), input=input_text, text=True, check=True,
                          capture_output=True, timeout=90).stdout


def ready_pods(excluded=()):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        items = json.loads(kube("get","pods","-l","app=eaep-capstone","-o","json"))["items"]
        ready = {p["metadata"]["name"]:p["metadata"]["uid"] for p in items
                 if not p["metadata"].get("deletionTimestamp")
                 and any(c["type"]=="Ready" and c["status"]=="True" for c in p["status"].get("conditions",[]))}
        if len(ready) == 2 and not set(ready.values()).intersection(excluded):
            return ready
        time.sleep(2)
    raise TimeoutError("Expected two ready replicas and replacement of deleted pod")


# A probe inside each pod checks real HTTP through loopback and service DNS.
# The token comes from the deployed secret; never print it.
PROBE = r'''
import json, math, os, urllib.request, urllib.error
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
token=os.environ["EAEP_LAB_TOKEN"]
assert os.getuid()==10001
def call(base, path, auth=True, post=False):
    headers={"X-EAEP-Lab-Token":token} if auth else {}
    req=urllib.request.Request(base+path,headers=headers,method="POST" if post else "GET")
    try:
        with opener.open(req,timeout=15) as r:
            return r.status,json.load(r)
    except urllib.error.HTTPError as err:
        return err.code,{}
def outcome(base):
    assert call(base,"/health/live")[0]==200
    assert call(base,"/health/ready")[0]==200
    assert call(base,"/v1/support/T-10003",auth=False,post=True)[0]==401
    assert call(base,"/v1/support/T-other",post=True)[0]==404
    status,body=call(base,"/v1/support/T-10003",post=True)
    assert status==200
    prediction=body["prediction"]
    assert prediction["model_version"]=="ticket-urgency-v1"
    assert prediction["predicted_urgent"] is False
    assert math.isclose(prediction["urgency_probability"],0.3485544304534433,abs_tol=1e-8)
    assert body["ticket_status"]["status"]=="open"
    assert body["retrieval"]["context_ids"]==["t1/policy-01/r1/0-20"]
    assert body["generation"]["audit"]["outcome"]=="validated_draft"
    assert body["generation"]["staff_review_required"] is True
    assert body["production_approved"] is False
    return {"model":prediction["model_version"],"urgent":prediction["predicted_urgent"],
      "probability":prediction["urgency_probability"],"context":body["retrieval"]["context_ids"],
      "generation":body["generation"]["audit"]["outcome"],"review":body["generation"]["staff_review_required"]}
local=outcome("http://127.0.0.1:8000")
service=outcome("http://eaep-capstone:8000")
assert local==service
print(json.dumps(local))
'''


def probe(pods):
    return {name:json.loads(kube("exec","-i",name,"--","python","-",input_text=PROBE)) for name in pods}


def main():
    before=ready_pods()
    business=probe(before)
    assert len({json.dumps(v,sort_keys=True) for v in business.values()})==1
    victim=sorted(before)[0]
    uid=before[victim]
    kube("delete","pod",victim,"--wait=true","--timeout=60s")
    after=ready_pods((uid,))
    assert set(after.values())!=set(before.values())
    results=probe(after)
    assert all(v==next(iter(business.values())) for v in results.values())
    report={"scope":"isolated_kind_stateless_capstone","initial_replicas":len(before),"recovered_replicas":len(after),
            "pod_replaced":uid not in after.values(),"business_result_equal":True,
            "authorization_and_scope_denial":True,"service_dns_and_loopback_http":True,
            "production_approved":False,"business_result":next(iter(results.values()))}
    Path("reports/kubernetes_stability.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
