"""Validation-only selection of sensitive-layer-preserving INT8 coverage."""
import copy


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


def choose_on_validation(model, tokenizer, validation_rows, evaluate, policy):
    """Predeclared feed-forward-only schedules; rank without seeing either holdout."""
    from torch import nn
    names=[name for name,m in model.model.named_modules()
           if isinstance(m,nn.Linear) and name.endswith(".mlp.down_proj")]
    if not names:
        raise RuntimeError("No recognized FFN projection layers")
    counts=sorted({len(names),max(1,len(names)//2),max(1,len(names)//4),min(2,len(names))},reverse=True)
    trials=[]
    for n in counts:
        selected=names[:n]
        candidate=apply_selected(copy.deepcopy(model),selected)
        metrics=evaluate(candidate,tokenizer,validation_rows)
        trials.append({"modules":selected,"validation":metrics})
        del candidate
    passing=[r for r in trials if r["validation"]["accuracy"]>=policy["validation_accuracy_floor"]
             and r["validation"]["review_recall"]>=policy["heldout_review_recall_floor"]]
    # Prefer best measured validation accuracy, then recall, then broader INT8 coverage.
    # No claim that the winning profile is the globally best compression.
    if not passing:
        raise RuntimeError("No selective INT8 schedule passed validation")
    best=max(passing,key=lambda r:(r["validation"]["accuracy"],r["validation"]["review_recall"],len(r["modules"])))
    return apply_selected(model,best["modules"]),best["modules"],trials
