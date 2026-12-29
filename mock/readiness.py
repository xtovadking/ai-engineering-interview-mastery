"""Self-assessment example, not hiring prediction or psychometric calibration."""
from mock.score import weighted_score

def assess(ratings, *, scope_passed, evidence_passed, recovery_passed):
    score = weighted_score(ratings)
    if any(type(gate) is not bool for gate in
           (scope_passed, evidence_passed, recovery_passed)):
        raise ValueError("Explicit boolean safety gate decisions required")
    if not (scope_passed and evidence_passed and recovery_passed):
        outcome = "Critical competency requires correction"
    elif score >= 85:
        outcome = "Strong preparation"
    elif score >= 70:
        outcome = "Good preparation; targeted revision"
    elif score >= 55:
        outcome = "Developing competency"
    else:
        outcome = "Foundational revision required"
    return {"score": score, "assessment": outcome}

if __name__ == "__main__":
    print(assess({
        "Technical accuracy":3,
        "Problem formulation and reasoning":3,
        "Implementation correctness":4,
        "Architectural trade-offs":3,
        "Production reliability and security":2,
        "Technical communication":3,
    }, scope_passed=True, evidence_passed=True, recovery_passed=False))
