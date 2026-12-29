"""Reconstructed CPU exercise; actual training requires pinned downloaded model."""
import argparse,json,hashlib,math
from pathlib import Path
MODEL="HuggingFaceTB/SmolLM2-135M"
REVISION="93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
ADAPTER=Path("artifacts/adaptation/support-route-lora-v1")
MAX_LENGTH = 96
ROUTES = ("routine", "review")

def encode_example(tokenizer, text, route):
    if route not in ROUTES:
        raise ValueError("Unknown routing label")

    prompt = (
        "Classify as routine or review.\n"
        f"Support request: {text}\n"
        "Route:"
    )

    prefix = tokenizer.encode(
        prompt, add_special_tokens=False
    )

    completion = tokenizer.encode(
        " " + route, add_special_tokens=False
    )
    completion += [tokenizer.eos_token_id]

    input_ids = prefix + completion

    if len(input_ids) > MAX_LENGTH:
        raise ValueError("Context budget exceeded")

    padding = MAX_LENGTH - len(input_ids)

    return {
        "input_ids": (
            input_ids
            + [tokenizer.pad_token_id] * padding
        ),
        "attention_mask": (
            [1] * len(input_ids) + [0] * padding
        ),
        "labels": (
            [-100] * len(prefix)
            + completion
            + [-100] * padding
        ),
    }

def tokenizer_for_model(download=False):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=not download)
    if t.eos_token_id is None:raise ValueError("Missing EOS token")
    if t.pad_token_id is None:t.pad_token=t.eos_token
    return t
def base_model(download=False):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=not download
    ).cpu().float()
def load_rows():
    p=Path("datasets/adaptation.jsonl");data=p.read_bytes()
    m=json.loads(p.with_suffix(".manifest.json").read_text())
    rows=[json.loads(s) for s in data.splitlines()]
    if hashlib.sha256(data).hexdigest()!=m["sha256"] or len(rows)!=m["rows"] or len({r["text"] for r in rows})!=len(rows):raise ValueError("Adaptation data mismatch")
    return rows
def batchify(tokenizer,rows):
    import torch
    items=[encode_example(tokenizer,r["text"],r["route"]) for r in rows]
    return {k:torch.tensor([r[k] for r in items],dtype=torch.long) for k in items[0]}
def route_scores(model,t,row):
    import torch
    model.eval()
    scores={}
    with torch.inference_mode():
        for route in ROUTES:
            x=batchify(t,[{**row,"route":route}]); logits=model(input_ids=x["input_ids"],attention_mask=x["attention_mask"]).logits[:,:-1]
            y=x["labels"][:,1:];mask=y.ne(-100)
            scores[route]=float(torch.log_softmax(logits[mask],dim=-1).gather(1,y[mask].unsqueeze(1)).sum())
    return scores
def route_from_scores(scores, review_margin=0.0):
    if set(scores)!=set(ROUTES) or any(not math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid continuation scores")
    if not math.isfinite(review_margin) or not 0<=review_margin<=4:
        raise ValueError("Invalid review margin")
    return "routine" if scores["routine"]-scores["review"]>=review_margin else "review"
def score(model,t,row,review_margin=0.0):
    return route_from_scores(route_scores(model,t,row),review_margin)
def metrics_for_predictions(pairs):
    pairs=list(pairs)
    pos=[p for g,p in pairs if g=="review"]
    return {"accuracy":sum(g==p for g,p in pairs)/len(pairs),"review_recall":sum(p=="review" for p in pos)/len(pos),"rows":len(pairs)}
def evaluate(model,t,rows,review_margin=0.0):
    return metrics_for_predictions((r["route"],score(model,t,r,review_margin)) for r in rows)
def train(download=False, stabilization=False):
    import torch
    from peft import LoraConfig,TaskType,get_peft_model,PeftModel
    torch.manual_seed(17);torch.set_num_threads(4)
    t=tokenizer_for_model(download);base=base_model(download);base.config.use_cache=False
    rows=load_rows(); splits={k:[r for r in rows if r["split"]==k] for k in ("train","validation","test")}
    if stabilization:
        from eaep.optimization.stability_data import stabilization_splits
        splits = stabilization_splits(rows)
    # The predeclared number of epochs is selected before inference; neither test split
    # informs training or checkpoint selection.
    epochs = 5 if stabilization else 2
    baseline={k:evaluate(base,t,v) for k,v in splits.items() if k!="train"}
    model=get_peft_model(base,LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],lora_dropout=0,bias="none"))
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=5e-4);updates=0
    for _ in range(epochs):
        model.train()
        order=torch.randperm(len(splits["train"])).tolist()
        for offset in range(0,len(order),4):
            batch=batchify(t,[splits["train"][i] for i in order[offset:offset+4]])
            opt.zero_grad(set_to_none=True);loss=model(**batch).loss
            if not torch.isfinite(loss):raise RuntimeError("Invalid loss")
            loss.backward()
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise RuntimeError("Frozen gradient")
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True);opt.step();updates+=1
    ADAPTER.mkdir(parents=True,exist_ok=True);model.save_pretrained(str(ADAPTER),safe_serialization=True)
    original={k:evaluate(model,t,v) for k,v in splits.items() if k!="train"}
    reloaded=PeftModel.from_pretrained(base_model(download),str(ADAPTER))
    restored={k:evaluate(reloaded,t,v) for k,v in splits.items() if k!="train"}
    if original!=restored:raise RuntimeError("Adapter reload disagreement")
    report={"scope":"reconstructed_synthetic_fixture","model":MODEL,"revision":REVISION,"seed":17,"updates":updates,"trainable":sum(p.numel() for p in params),"total":sum(p.numel() for p in model.parameters()),"data_sha256":hashlib.sha256(Path("datasets/adaptation.jsonl").read_bytes()).hexdigest(),"baseline":baseline,"candidate":restored,"production_approved":False}
    report["training_profile"] = "stabilization-v1" if stabilization else "original-v1"
    report["epochs"] = epochs
    report["split_counts"] = {k:len(v) for k,v in splits.items()}
    if stabilization:
        from eaep.optimization.stability_data import data_identity
        report["stability_data_sha256"] = data_identity()
    (ADAPTER/"eaep_manifest.json").write_text(json.dumps(report,indent=2))
    Path("reports/adaptation.json").write_text(json.dumps(report,indent=2));return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--download",action="store_true");p.add_argument("--stabilization",action="store_true");args=p.parse_args();print(json.dumps(train(args.download,args.stabilization),indent=2))
