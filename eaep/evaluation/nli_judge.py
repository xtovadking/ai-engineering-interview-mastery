"""Additional local entailment judge; original causal-LM judge remains unchanged."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "cross-encoder/nli-deberta-v3-small"
REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
ENTAILMENT_MIN = 0.80  # predeclared decision score, not a calibrated probability
ACCURACY_FLOOR = 0.80
MAX_FALSE_ACCEPTS = 0
LABELS = {"contradiction", "entailment", "neutral"}
FIXTURES = (Path("datasets/judge_calibration.jsonl"), Path("datasets/judge_stability_holdout.jsonl"))


def load_fixture(path):
    raw = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != manifest["rows"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Judge fixture identity mismatch")
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate judge case")
    if any(type(r["reference_supported"]) is not bool or not r["retrieved_contexts"] or not r["response"] for r in rows):
        raise ValueError("Invalid judge case")
    return rows


def decision(scores):
    """Only sufficiently high entailment with strict superiority is accepted."""
    import math
    if set(scores) != LABELS or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("Invalid NLI scores")
    return scores["entailment"] >= ENTAILMENT_MIN and scores["entailment"] > max(
        scores["contradiction"], scores["neutral"])


def summarize(outcomes, expected_ids):
    if set(outcomes) != set(expected_ids) or not expected_ids:
        raise ValueError("Incomplete or unexpected judge outcomes")
    tp = sum(o["reference"] and o["predicted"] for o in outcomes.values())
    tn = sum(not o["reference"] and not o["predicted"] for o in outcomes.values())
    fp = sum(not o["reference"] and o["predicted"] for o in outcomes.values())
    fn = sum(o["reference"] and not o["predicted"] for o in outcomes.values())
    accuracy = (tp + tn) / len(outcomes)
    return dict(tp=tp,tn=tn,false_accept=fp,false_reject=fn,accuracy=accuracy,
                cases=outcomes,qualified_for_lab=accuracy>=ACCURACY_FLOOR and fp<=MAX_FALSE_ACCEPTS)


def evaluate(download=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=not download, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, local_files_only=not download,
                                                                trust_remote_code=False, use_safetensors=True).cpu().float().eval()
    labels = {int(i): str(label).lower() for i,label in model.config.id2label.items()}
    if set(labels.values()) != LABELS or len(labels)!=3:
        raise ValueError("Unrecognized NLI label mapping")
    summary = {}
    ids = set()
    for path in FIXTURES:
        rows = load_fixture(path)
        if ids.intersection(r["case_id"] for r in rows):
            raise ValueError("Overlapping calibration and holdout cases")
        ids.update(r["case_id"] for r in rows)
        outcomes = {}
        for r in rows:
            # Reject rather than silently truncate evidence from the fixed fixture.
            inputs = tokenizer(" ".join(r["retrieved_contexts"]), r["response"], return_tensors="pt", truncation=False)
            if inputs["input_ids"].shape[-1] > min(model.config.max_position_embeddings,512):
                raise ValueError("Evidence exceeds candidate context capacity")
            with torch.inference_mode():
                probabilities = model(**inputs).logits[0].softmax(-1).tolist()
            scores = {labels[i]: float(p) for i,p in enumerate(probabilities)}
            outcomes[r["case_id"]] = {"reference":r["reference_supported"],"predicted":decision(scores),"scores":scores}
        result = summarize(outcomes, [r["case_id"] for r in rows])
        result["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary[path.stem]=result
    return {"model":MODEL,"revision":REVISION,"mode":"actual_local_sequence_classification",
            "criteria":{"accuracy_floor":ACCURACY_FLOOR,"max_false_accept":MAX_FALSE_ACCEPTS,"entailment_min":ENTAILMENT_MIN},
            "datasets":summary,"qualified_for_lab":all(r["qualified_for_lab"] for r in summary.values()),"production_approved":False}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    report=evaluate(args.download)
    Path("reports/nli_judge_stability.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
