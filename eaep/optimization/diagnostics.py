def diagnose_release(report):
    findings=[]
    for data in report["candidates"].values():
        findings.extend(data["reasons"])
        if not data["qualified"]:findings.append("candidate_failed_release_gate")
    if not report["production_approved"]:findings.append("production_approval_pending")
    findings.append("gpu_serving_unverified")
    return list(dict.fromkeys(findings))
