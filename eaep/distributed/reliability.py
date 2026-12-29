from dataclasses import dataclass

@dataclass(frozen=True)
class Replica:
    name: str
    release_id: str
    ready: bool
    reserved_tokens: int
    token_budget: int


def choose_replica(replicas, release_id, requested_tokens):
    if type(requested_tokens) is not int or requested_tokens <= 0: raise ValueError("Invalid token reservation")
    eligible = [
        replica for replica in replicas
        if replica.ready
        and replica.release_id == release_id
        and replica.token_budget > 0
        and (
            replica.reserved_tokens + requested_tokens
            <= replica.token_budget
        )
    ]

    if not eligible:
        return None

    return min(
        eligible,
        key=lambda replica: (
            replica.reserved_tokens + requested_tokens
        ) / replica.token_budget
    )
def summarize(events,slo,limit_ms):
    from math import isfinite
    rows=list(events)
    if not rows or not 0<slo<1 or limit_ms<=0 or any(type(e["success"])!=bool or not isfinite(e["latency_ms"]) or e["latency_ms"]<0 for e in rows):raise ValueError("Invalid SLI inputs")
    n=len(rows); ok=sum(e["success"] for e in rows)
    return dict(availability=ok/n,combined_latency_sli=sum(e["success"] and e["latency_ms"]<=limit_ms for e in rows)/n,error_budget_burn_ratio=(n-ok)/(n*(1-slo)))
if __name__=="__main__":
    print(choose_replica([Replica("a","v1",True,20,100),Replica("b","v1",True,10,100)],"v1",5))
