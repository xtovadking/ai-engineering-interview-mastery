from pathlib import Path
import json,hashlib
def load_golden():
    p=Path("datasets/eval_golden.jsonl");raw=p.read_bytes();m=json.loads(p.with_suffix(".manifest.json").read_text())
    rows=[json.loads(x) for x in raw.splitlines()]
    if len(rows)!=m["rows"] or hashlib.sha256(raw).hexdigest()!=m["sha256"] or len({r["case_id"] for r in rows})!=len(rows):raise ValueError("Golden set mismatch")
    return rows
def structural_pass(row):
    retrieved = set(row["retrieved_ids"])
    cited = row["citation_ids"]

    if len(cited) != len(set(cited)):
        return False

    if not set(cited) <= retrieved:
        return False

    if row["status"] == "draft":
        return bool(row["response"].strip() and cited)

    return (
        row["status"] == "needs_review"
        and not row["response"]
        and not cited
    )

def id_metrics(row):
    retrieved=set(row["retrieved_ids"]);reference=set(row["reference_ids"]);overlap=len(retrieved&reference)
    return {"recall":overlap/len(reference) if reference else None,"precision":overlap/len(retrieved) if retrieved else None}
