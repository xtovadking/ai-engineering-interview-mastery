"""Optional real local model evaluation using continuation log likelihood."""
from eaep.evaluation.golden import load_golden
MODEL="HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION="12fd25f77366fa6b3b4b768ec3050bf629380bac"
def judge(download=False, rows=None):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    t=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=not download)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=not download).cpu().float().eval()
    results={}
    for r in (load_golden() if rows is None else rows):
        if r["reference_supported"] is None:continue
        prefix=t.encode("Evidence: "+" ".join(r["retrieved_contexts"])+"\nClaim: "+r["response"]+"\nIs the claim supported? Answer Yes or No:",add_special_tokens=False)
        def score(answer):
            suffix=t.encode(" "+answer,add_special_tokens=False)
            ids=torch.tensor([prefix+suffix])
            with torch.inference_mode():lp=m(ids).logits[0].log_softmax(-1)
            return sum(float(lp[len(prefix)+i-1,token]) for i,token in enumerate(suffix))
        results[r["case_id"]]={"reference":r["reference_supported"],"predicted":score("Yes")>score("No")}
    return results
def calibrate(download=False):
    import json,hashlib
    from pathlib import Path
    p=Path("datasets/judge_calibration.jsonl")
    raw=p.read_bytes();manifest=json.loads(p.with_suffix(".manifest.json").read_text())
    rows=[json.loads(x) for x in raw.splitlines()]
    if len(rows)!=manifest["rows"] or hashlib.sha256(raw).hexdigest()!=manifest["sha256"]:
        raise ValueError("Calibration identity mismatch")
    if len({r["case_id"] for r in rows})!=len(rows):raise ValueError("Duplicate calibration case")
    outcomes=judge(download,rows)
    tp=sum(v["reference"] and v["predicted"] for v in outcomes.values())
    tn=sum(not v["reference"] and not v["predicted"] for v in outcomes.values())
    fp=sum(not v["reference"] and v["predicted"] for v in outcomes.values())
    fn=sum(v["reference"] and not v["predicted"] for v in outcomes.values())
    if tp+tn+fp+fn!=len(rows):raise ValueError("Incomplete judge output")
    accuracy=(tp+tn)/len(rows)
    return {"model":MODEL,"revision":REVISION,"dataset_sha256":manifest["sha256"],
            "mode":"actual_local_CausalLM_continuation_scores","cases":outcomes,
            "tp":tp,"tn":tn,"false_accept":fp,"false_reject":fn,"accuracy":accuracy,
            "criteria":{"accuracy_floor":.8,"max_false_accept":0},
            "qualified_for_lab":accuracy>=.8 and fp==0,"production_approved":False}

if __name__=="__main__":
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument("--download",action="store_true");p.add_argument("--calibrate",action="store_true");a=p.parse_args()
    result=calibrate(a.download) if a.calibrate else judge(a.download)
    if a.calibrate:
        from pathlib import Path
        Path("reports/judge_calibration.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
