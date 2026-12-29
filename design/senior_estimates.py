from decimal import Decimal
from design.estimates import capacity
def generation_capacity(daily_requests,generation_share,peak_multiplier,replica_rps,utilization,mean_seconds):
    if not 0<generation_share<=1: raise ValueError("Invalid share")
    daily=daily_requests*generation_share
    c=capacity(daily, peak_multiplier, mean_seconds, 1,replica_rps,utilization)
    return dict(daily_drafts=daily,peak_generation_rps=c["peak_rps"],estimated_mean_in_flight_at_peak=c["estimated_in_flight_at_peak"],active_replicas=c["active_replicas"],replicas_for_single_loss=c["active_replicas"]+1)
def token_cost(drafts,input_tokens,output_tokens,input_rate,output_rate):
    v=[Decimal(str(x)) for x in (drafts,input_tokens,output_tokens,input_rate,output_rate)]
    if any(not x.is_finite() or x<0 for x in v):raise ValueError("Invalid cost assumptions")
    d,i,o,ir,orr=v
    return d*(i*ir+o*orr)/Decimal(1000000)
