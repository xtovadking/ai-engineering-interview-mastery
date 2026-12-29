from eaep.contracts import TicketInput
from eaep.generation.contracts import Evidence, ProviderResult
from eaep.generation.governance import POLICY_TEXT, reviewed_fixture_gate
from eaep.generation.providers.base import ProviderFailure
from eaep.generation.providers.fixture import FixtureProvider
from eaep.generation.routing import Route
from eaep.generation.service import generate_support


def local_ticket():
    return TicketInput(
        tenant_id="t1", ticket_id="T-10003", text="Cannot access account",
        status="open", age_hours=2, retries=1
    )


def local_evidence():
    return [
        Evidence(tenant_id="t2", evidence_id="private-02",
                 text="Another tenant's private account procedure."),
        Evidence(tenant_id="t1", evidence_id="policy-01", text=POLICY_TEXT)
    ]


def run_fixture(provider, token_budget=960, routes=None):
    if routes is None:
        routes = [Route(provider, 1000, 400)]
    return generate_support(
        local_ticket(), "t1", local_evidence(), routes,
        verify_draft=reviewed_fixture_gate, token_budget=token_budget
    )


if __name__ == "__main__":
    scenarios = {
        "valid": run_fixture(FixtureProvider()),
        "malformed": run_fixture(FixtureProvider(outcome=ProviderResult(
            status="completed", text="{invalid"
        ))),
        "refused": run_fixture(FixtureProvider(outcome=ProviderResult(status="refused"))),
        "incomplete": run_fixture(FixtureProvider(outcome=ProviderResult(status="incomplete"))),
        "budget": run_fixture(FixtureProvider(), token_budget=479),
        "fallback": run_fixture(None, routes=[
            Route(FixtureProvider("fixture-primary", ProviderFailure("fixture-primary", True, 503)), 1000, 400),
            Route(FixtureProvider("fixture-secondary"), 1000, 400)
        ])
    }
    for label, outcome in scenarios.items():
        print(label, outcome.audit.outcome, outcome.response.status,
              outcome.staff_review_required)
    print(scenarios["valid"].model_dump_json(indent=2))
