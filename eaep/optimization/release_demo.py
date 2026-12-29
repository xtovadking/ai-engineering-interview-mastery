import json,time,threading
from eaep.optimization.release import assess
from eaep.contracts import TicketAssessment,TicketInput
lock=threading.BoundedSemaphore(1)
def route_ticket(ticket,report,scorer=None):
    manual=lambda reason:{"assessment":TicketAssessment(tenant_id=ticket.tenant_id,ticket_id=ticket.ticket_id,requires_review=True).model_dump(),"source":"manual_review","reason":reason}
    if not report.get("active"):return manual("no_qualified_local_model")
    if len(ticket.text)>1000 or ticket.status=="closed":return manual("outside_policy")
    if not lock.acquire(blocking=False):return manual("capacity")
    try:
        start=time.perf_counter()
        if scorer is None:return manual("runtime_not_loaded")
        route=scorer(ticket.text)
        if (time.perf_counter()-start)*1000>1500 or route not in ("routine","review"):return manual("deadline_or_invalid")
        return {"assessment":TicketAssessment(tenant_id=ticket.tenant_id,ticket_id=ticket.ticket_id,requires_review=route=="review").model_dump(),"source":report["active"],"reason":"local_candidate_only"}
    except Exception:return manual("inference_failed")
    finally:lock.release()
def demo():
    report=assess();ticket=TicketInput(tenant_id="t1",ticket_id="OPT-DEMO",text="Please send my invoice",status="open",age_hours=1,retries=0)
    scorer=None
    if report["active"]:
        try:
            from eaep.optimization.benchmark import merged_model
            from eaep.optimization.lora import tokenizer_for_model,score
            model=merged_model();t=tokenizer_for_model();review_margin=0.0
            if report["active"]=="int8":
                import torch
                from pathlib import Path
                evidence=json.loads(Path("reports/benchmark_int8.json").read_text())
                if evidence.get("training_profile")=="stabilization-v1":
                    from eaep.optimization.selective_quantization import apply_selected
                    model=apply_selected(model,evidence["quantized_module_names"])
                    review_margin=evidence["review_margin"]
                else:
                    torch.ao.quantization.quantize_dynamic(model.model,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
            scorer=lambda text:score(model,t,{"text":text},review_margin)
        except Exception:pass
    return route_ticket(ticket,report,scorer)
if __name__=="__main__":print(json.dumps(demo(),indent=2))
