"""Validation-only selection of sensitive-layer-preserving INT8 coverage."""
import copy
from eaep.optimization.lora import route_scores, route_from_scores, metrics_for_predictions


def apply_selected(model, names):
    from torch import nn
    from torch.ao.quantization import quantize_dynamic
    import torch
    available={name for name,m in model.model.named_modules() if isinstance(m,nn.Linear)}
    if not names or len(set(names))!=len(names) or not set(names)<=available:
        raise ValueError("Invalid selective quantization layer manifest")
    quantize_dynamic(model.model, set(names), dtype=torch.qint8, inplace=True)
    actual={name for name,m in model.model.named_modules()
            if isinstance(m,torch.ao.nn.quantized.dynamic.Linear)}
    if actual!=set(names):
        raise RuntimeError("Selective quantization layer mismatch")
    return model


MARGINS=(0.0,0.25,0.5,1.0,2.0,4.0)

def choose_on_validation(model, tokenizer, validation_rows, policy):
    """Predeclared feed-forward-only schedules; rank without seeing either holdout."""
    from torch import nn
    names=[name for name,m in model.model.named_modules()
           if isinstance(m,nn.Linear) and name.endswith(".mlp.down_proj")]
    if not names:
        raise RuntimeError("No recognized FFN projection layers")
    counts=sorted({len(names),max(1,len(names)//2),max(1,len(names)//4),min(2,len(names)),1},reverse=True)
    trials=[]
    for n in counts:
        selected=names[:n]
        candidate=apply_selected(copy.deepcopy(model),selected)
        scores=[(r["route"],route_scores(candidate,tokenizer,r)) for r in validation_rows]
        for margin in MARGINS:
            metrics=metrics_for_predictions((gold,route_from_scores(v,margin)) for gold,v in scores)
            trials.append({"modules":selected,"review_margin":margin,"validation":metrics})
        del candidate
    passing=[r for r in trials if r["validation"]["accuracy"]>=policy["validation_accuracy_floor"]
             and r["validation"]["review_recall"]>=policy["heldout_review_recall_floor"]]
    # Review false negatives are costly: prioritize validation recall, then accuracy.
    # On ties, prefer greater compression coverage, then smaller review margin.
    if not passing:
        raise RuntimeError("No selective INT8 schedule passed validation")
    best=max(passing,key=lambda r:(r["validation"]["review_recall"],r["validation"]["accuracy"],len(r["modules"]),-r["review_margin"]))
    return apply_selected(model,best["modules"]),best["modules"],best["review_margin"],trials
