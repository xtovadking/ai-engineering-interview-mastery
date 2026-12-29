from dataclasses import dataclass
from time import monotonic

from pydantic import BaseModel

from eaep.generation.providers.base import TextProvider, ProviderFailure


class RouteAttempt(BaseModel):
    provider: str
    model: str
    estimated_input_tokens: int | None = None
    reserved_tokens: int = 0
    outcome: str = "considered"
    status_code: int | None = None


class RoutingUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Route:
    provider: TextProvider
    context_limit: int
    output_limit: int


def generate_with_fallback(request, approved_routes, *,
                           token_budget, deadline_seconds, streaming=False, attempts=None):
    """One attempt per approved route; token budget reserves every attempted call."""
    if token_budget <= 0 or deadline_seconds <= 0:
        raise ValueError("Positive token budget and deadline required")
    routes = list(approved_routes)
    identities = [(r.provider.name, r.provider.model) for r in routes]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate provider route")
    deadline = monotonic() + deadline_seconds
    reserved = 0

    def remaining():
        duration = deadline - monotonic()
        if duration <= 0:
            raise TimeoutError("Generation deadline exceeded")
        return duration

    for route in routes:
        provider = route.provider
        attempt = RouteAttempt(provider=provider.name, model=provider.model)
        if attempts is not None:
            attempts.append(attempt)
        if request.max_output_tokens > route.output_limit:
            attempt.outcome = "output_limit"
            continue
        try:
            input_tokens = provider.count_input(request, remaining())
            if input_tokens < 0:
                raise ValueError("Invalid provider token count")
            attempt.estimated_input_tokens = input_tokens
            estimated = input_tokens + request.max_output_tokens
            if estimated > route.context_limit:
                attempt.outcome = "context_limit"
                continue
            if reserved + estimated > token_budget:
                attempt.outcome = "token_budget"
                continue
            reserved += estimated
            attempt.reserved_tokens = estimated
            generate = provider.generate_stream if streaming else provider.generate
            result = generate(request, remaining())
            remaining()
            attempt.outcome = result.status
            # Refusal/incomplete is returned, not replayed. Validation is separate.
            return result
        except TimeoutError:
            attempt.outcome = "deadline_exceeded"
            raise
        except ProviderFailure as exc:
            attempt.outcome = "provider_failure"
            attempt.status_code = exc.status_code
            if not exc.retryable:
                raise
            # Failed/ambiguous attempts remain reserved; no auto retry of same route.
            remaining()
    raise RoutingUnavailable("No eligible route completed within the request budget")
