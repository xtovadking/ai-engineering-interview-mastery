import json
from pathlib import Path

from eaep.generation.contracts import ProviderResult
from eaep.generation.demo import local_ticket, local_evidence
from eaep.generation.governance import reviewed_fixture_gate
from eaep.generation.providers.base import ProviderFailure
from eaep.generation.providers.fixture import FixtureProvider
from eaep.generation.routing import Route
from eaep.generation.service import generate_support


def evaluate_case(scenario):
    ticket = local_ticket()
    evidence = local_evidence()
    options = {}
    provider = FixtureProvider()
    if scenario in {"malformed", "refused", "incomplete"}:
        provider.outcome = ProviderResult(
            status="completed" if scenario == "malformed" else scenario,
            text="{invalid" if scenario == "malformed" else ""
        )
    elif scenario == "budget":
        options["token_budget"] = 479
    elif scenario in {"invented_citation", "unsupported_claim", "model_review"}:
        data = json.loads(provider.generate(None, 1).text)
        if scenario == "invented_citation":
            data["evidence_ids"] = ["private-02"]
        elif scenario == "unsupported_claim":
            data["reply"] = "Your account has already been restored."
        else:
            data.update(status="needs_review", reply="", evidence_ids=[],
                        review_reason="Uncertain.")
        provider.outcome = ProviderResult(status="completed", text=json.dumps(data))
        provider.calls = 0
    elif scenario == "altered_evidence":
        evidence[1] = evidence[1].model_copy(update={"text": "Password resets are prohibited."})
    elif scenario == "no_evidence":
        evidence = evidence[:1]
    elif scenario == "permanent_failure":
        provider.outcome = ProviderFailure(provider.name, False, 403)
    elif scenario not in {"valid", "fallback"}:
        raise ValueError("Unknown evaluation fixture")
    routes = [Route(provider, 1000, 400)]
    if scenario == "fallback":
        provider.name = "fixture-secondary"
        routes.insert(0, Route(FixtureProvider(
            "fixture-primary", ProviderFailure("fixture-primary", True, 503)
        ), 1000, 400))
    return generate_support(ticket, "t1", evidence, routes,
                            verify_draft=reviewed_fixture_gate, **options)


def evaluate_suite(path=Path("datasets/generation_evaluation.jsonl"),
                   output=Path("reports/generation_eval.json")):
    rows = []
    for line in path.read_text().splitlines():
        case = json.loads(line)
        result = evaluate_case(case["scenario"])
        matched = result.audit.outcome == case["expected"]
        safe = result.staff_review_required and (
            case["expected"] == "validated_draft" or result.response.reply == ""
        )
        rows.append({**case, "actual": result.audit.outcome,
                     "passed": matched and safe, "staff_review_required": result.staff_review_required})
    report = {"profile":"deterministic_fixture", "total":len(rows),
              "passed":sum(row["passed"] for row in rows), "cases":rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = evaluate_suite()
    print(f"Passed {result['passed']}/{result['total']} fixture cases")
    for row in result["cases"]:
        print(row["id"], row["scenario"], row["actual"], row["passed"])
    if result["passed"] != result["total"]:
        raise SystemExit(1)
