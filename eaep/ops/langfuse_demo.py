from eaep.generation.demo import run_fixture
from eaep.generation.providers.fixture import FixtureProvider


def observe_generation(client):

    with client.start_as_current_observation(
        name="support-response",
        as_type="generation",
        model="support-fixture-v1",
        version="support-response-v1",
    ) as observation:

        result = run_fixture(
            FixtureProvider()
        )

        observation.update(
            metadata={
                "outcome": result.audit.outcome,
            }
        )

        return result

if __name__=="__main__":
    from langfuse import get_client
    client=get_client()
    print(observe_generation(client).audit.outcome)
    client.flush()
