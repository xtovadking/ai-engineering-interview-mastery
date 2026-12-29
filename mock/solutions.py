"""Runnable original mock solutions; not additional counted coding challenges."""
from collections import Counter, deque
import numpy as np
from pydantic import BaseModel, ConfigDict


def rolling_alerts(events, window=60, limit=3):
    """Nondecreasing integer timestamps, (t-window,t], one output per crossing."""
    if window <= 0 or limit <= 0:
        raise ValueError("Positive window and limit required")
    active, counts, alerts = deque(), Counter(), []
    previous = None
    for timestamp, tenant in events:
        if previous is not None and timestamp < previous:
            raise ValueError("Events must be ordered")
        previous = timestamp
        while active and active[0][0] <= timestamp - window:
            _, expired = active.popleft()
            counts[expired] -= 1
            if not counts[expired]:
                del counts[expired]
        active.append((timestamp, tenant))
        counts[tenant] += 1
        if counts[tenant] == limit:
            alerts.append((timestamp, tenant))
    return alerts


SQL = """
WITH ranked AS (
    SELECT ticket_id, team_id, urgency_probability,
           ROW_NUMBER() OVER (
               PARTITION BY team_id
               ORDER BY urgency_probability DESC, ticket_id
           ) AS rn
    FROM predictions
    WHERE tenant_id = :tenant
      AND model_version = :version
      AND urgency_probability >= :threshold
)
SELECT ticket_id, team_id, urgency_probability
FROM ranked
WHERE rn <= 2
ORDER BY team_id, rn
"""


def masked_softmax(scores, mask):
    """Finite 2D scores; boolean mask; zero for fully masked rows."""
    scores = np.asarray(scores, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if scores.ndim != 2 or scores.shape != mask.shape or not np.isfinite(scores).all():
        raise ValueError("Expected matching matrices with finite scores")
    masked = np.where(mask, scores, -np.inf)
    maximum = masked.max(axis=-1, keepdims=True, initial=-np.inf)
    maximum = np.where(mask.any(axis=-1, keepdims=True), maximum, 0.0)
    weights = np.exp(masked - maximum)
    total = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def citation_gate(citations, supplied_ids):
    """Structural validation only; not a semantic grounding check."""
    return bool(citations) and set(citations).issubset(supplied_ids)


class TicketStatusArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    ticket_id: str


def authorize_status(args, principal_tenant, permitted_tickets):
    if (principal_tenant, args.ticket_id) not in permitted_tickets:
        raise PermissionError("Resource outside authorized scope")
    return principal_tenant, args.ticket_id
