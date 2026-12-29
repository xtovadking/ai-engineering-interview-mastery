from math import ceil, isfinite
def capacity(daily_requests, peak_multiplier, mean_latency_seconds, payload_bytes, replica_rps, target_utilization):
    values=(daily_requests,peak_multiplier,mean_latency_seconds,payload_bytes,replica_rps,target_utilization)
    if not all(isfinite(v) and v>0 for v in values) or target_utilization>1:
        raise ValueError("Invalid capacity assumptions")
    avg=daily_requests/86400
    peak=avg*peak_multiplier
    return dict(average_rps=avg,peak_rps=peak,estimated_in_flight_at_peak=peak*mean_latency_seconds,
                raw_bytes_per_day=daily_requests*payload_bytes,active_replicas=ceil(peak/(replica_rps*target_utilization)))
