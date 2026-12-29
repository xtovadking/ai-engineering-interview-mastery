from contextlib import contextmanager
from time import perf_counter
class Telemetry:
    def __init__(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from prometheus_client import CollectorRegistry,Counter,Histogram
        self.exporter=InMemorySpanExporter();self.provider=TracerProvider(sampler=ALWAYS_ON);self.provider.add_span_processor(SimpleSpanProcessor(self.exporter));self.tracer=self.provider.get_tracer("eaep")
        self.registry=CollectorRegistry()
        self.requests=Counter("eaep_stage_requests_total","Completed stage attempts by outcome",["stage","outcome"],registry=self.registry)
        self.duration=Histogram("eaep_stage_duration_seconds","Stage execution duration",["stage"],registry=self.registry)
    @contextmanager
    def monitor_stage(self,stage,release_id=None):
        from opentelemetry.trace import Status,StatusCode
        if stage not in {"admission","worker","retrieval","generation","tool","validation"}:raise ValueError("Unknown stage")
        start=perf_counter();outcome="ok"
        with self.tracer.start_as_current_span(stage,record_exception=False,set_status_on_exception=False) as span:
            if release_id is not None:
                if not isinstance(release_id,str) or len(release_id)!=64 or any(x not in "0123456789abcdef" for x in release_id):raise ValueError("Invalid release fingerprint")
                span.set_attribute("eaep.release_id",release_id)
            try:yield span
            except Exception:
                outcome="error";span.set_status(Status(StatusCode.ERROR));raise
            finally:
                self.requests.labels(stage,outcome).inc();self.duration.labels(stage).observe(perf_counter()-start)
