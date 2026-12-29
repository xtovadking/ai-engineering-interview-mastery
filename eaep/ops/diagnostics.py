def judge_diagnostics(results):
    verdicts=list(results.values())
    if not verdicts:raise ValueError("Missing evaluation evidence")
    return {"examples":len(verdicts),"false_acceptances":sum(not r["reference"] and r["predicted"] for r in verdicts),"false_rejections":sum(r["reference"] and not r["predicted"] for r in verdicts)}

def diagnose():
    from pathlib import Path
    import json
    from eaep.evaluation.judge_fixture import replay
    from eaep.ops.drift import check_age_shift
    p=Path("reports/governed_release_rehearsal.json")
    return {"judge_fixture":judge_diagnostics(replay()),"drift":check_age_shift([1]*20+[6]*20+[24]*10,[1]*5+[6]*15+[24]*30),"release_evidence":json.loads(p.read_text()) if p.exists() else "pending_run_governed_release","production_approved":False}
if __name__=="__main__":
    import json;print(json.dumps(diagnose(),indent=2))
