"""Trust only author-generated local artifacts. Hashes do not authenticate origin."""
import hashlib,json
from pathlib import Path
from importlib.metadata import version
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def trusted_ml_candidate():
    import joblib
    report=json.loads(Path("reports/ml_baseline.json").read_text())
    path=Path("artifacts/ml")/report["artifact"]
    if digest(path)!=report["artifact_sha256"] or digest("datasets/tickets.jsonl")!=report["dataset_sha256"]:raise ValueError("Candidate artifact/dataset mismatch")
    for k,v in report["dependencies"].items():
        if version(k)!=v:raise ValueError("Incompatible dependency "+k)
    if not report["fixture_gate_passed"] or report["held_out_metrics"]["recall"]<report["minimum_recall"] or not 0<=report["threshold"]<=1:raise ValueError("ML fixture not qualified")
    bundle=joblib.load(path)
    if any(bundle[k]!=report[k] for k in ("model_version","features","threshold")):raise ValueError("Bundle mismatch")
    return report,bundle
def llm_release_manifest():
    from eaep.evaluation.golden import load_golden
    p=json.loads(Path("prompts/manifest.json").read_text())
    for entry in p["prompts"].values():
        if digest(Path("prompts")/entry["file"])!=entry["sha256"]:raise ValueError("Prompt hash mismatch")
    return {"model":"support-fixture-v1","prompt_version":"support-response-v1","prompt_manifest_sha256":digest("prompts/manifest.json"),"golden_sha256":digest("datasets/eval_golden.jsonl"),"golden_rows":len(load_golden()),"semantic_evaluation_status":"pending_independent_review","production_approved":False}
if __name__=="__main__":
    Path("reports/llm_release_manifest.json").write_text(json.dumps(llm_release_manifest(),indent=2));print(llm_release_manifest())
