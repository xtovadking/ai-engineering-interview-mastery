import json
from pathlib import Path
def heldout_reasons(candidate, baseline, policy):
    reasons = []

    if candidate["accuracy"] < policy["heldout_accuracy_floor"]:
        reasons.append("heldout_accuracy_below_floor")

    if candidate["accuracy"] < baseline["accuracy"]:
        reasons.append("heldout_accuracy_below_base")

    if (
        candidate["review_recall"]
        < policy["heldout_review_recall_floor"]
    ):
        reasons.append("heldout_review_recall_below_floor")

    if candidate["review_recall"] < baseline["review_recall"]:
        reasons.append("heldout_review_recall_below_base")
    return reasons


def assess():
    policy=json.loads(Path("eaep/optimization/release_policy.json").read_text());p=Path("reports/adaptation.json")
    baseline=json.loads(p.read_text())["baseline"]["test"] if p.exists() else None
    results={}
    for variant in ("fp32","int8"):
        p=Path(f"reports/benchmark_{variant}.json")
        if not p.exists() or baseline is None:results[variant]={"qualified":False,"reasons":["missing_reconstructed_benchmark_evidence"]};continue
        r=json.loads(p.read_text());reasons=heldout_reasons(r["heldout"],baseline,policy)
        if r["validation"]["accuracy"]<policy["validation_accuracy_floor"]:reasons.append("validation_below_floor")
        if r["batch1_cached_p95_ms"]>policy["batch1_cached_p95_ms_ceiling"]:reasons.append("latency_above_ceiling")
        if not r["cached_uncached_agree"]:reasons.append("cached_uncached_token_disagreement")
        results[variant]={"qualified":not reasons,"reasons":reasons}
    qualified=[v for v,r in results.items() if r["qualified"]]
    active=qualified[0] if qualified else None
    report={"candidates":results,"active":active,"production_approved":False,"scope":"local_lab_only"}
    # Local selection only; never authorizes production deployment.
    Path("reports/model_release.json").write_text(json.dumps(report,indent=2));return report
if __name__=="__main__":print(json.dumps(assess(),indent=2))
