"""Check local integrity, distinguish recovered source inventory from editorial totals."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unique(rows):
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate inventory identifiers")
    return len(ids)


def verify():
    for manifest in sorted((ROOT / "datasets").glob("*.manifest.json")):
        data = manifest.with_name(manifest.name.replace(".manifest.json", ".jsonl"))
        expected = read_json(manifest)
        if digest(data) != expected["sha256"] or len(jsonl(data)) != expected["rows"]:
            raise ValueError(f"Dataset integrity mismatch: {data.name}")
    for entry in read_json(ROOT/"datasets/manifest.json"):
        data = ROOT/"datasets"/entry["file"]
        if digest(data) != entry["sha256"] or len(jsonl(data)) != entry["rows"]:
            raise ValueError(f"Aggregate dataset manifest mismatch: {data.name}")
    knowledge = read_json(ROOT/"datasets/knowledge_release.json")
    if knowledge["dataset_sha256"] != digest(ROOT/"datasets/knowledge.jsonl"):
        raise ValueError("Knowledge release mismatch")
    prompt = read_json(ROOT/"prompts/manifest.json")
    for entry in prompt["prompts"].values():
        if digest(ROOT/"prompts"/entry["file"]) != entry["sha256"]:
            raise ValueError("Prompt integrity mismatch")
    ml = read_json(ROOT/"reports/ml_baseline.json")
    if ml["dataset_sha256"] != digest(ROOT/"datasets/tickets.jsonl"):
        raise ValueError("Candidate dataset mismatch")
    if digest(ROOT/"artifacts/ml/ticket-urgency-v1.candidate.joblib") != ml["artifact_sha256"]:
        raise ValueError("Candidate integrity mismatch")
    for metadata in sorted((ROOT/"artifacts/deep").glob("*.candidate.json")):
        info = read_json(metadata)
        if info["dataset_sha256"] != digest(ROOT/"datasets/tickets.jsonl"):
            raise ValueError(f"Weights dataset mismatch: {metadata.name}")
        if digest(metadata.with_suffix(".pt")) != info["artifact_sha256"]:
            raise ValueError(f"Weights integrity mismatch: {metadata.name}")
    questions = jsonl(ROOT/"interview/questions.jsonl")
    challenges = jsonl(ROOT/"challenges/inventory.jsonl")
    designs = jsonl(ROOT/"design/inventory.jsonl")
    for row in challenges:
        for part in row["artifact"].split(";"):
            path = part.strip().split("::")[0]
            if "/" in path and not (ROOT/path).is_file():
                raise ValueError(f"Missing challenge artifact: {row['id']}: {path}")
    for row in designs:
        if not (ROOT/row["artifact"]).is_file() or not (ROOT/row["rubric"]).is_file():
            raise ValueError(f"Missing design artifact: {row['id']}")
    cases = {path.stem for path in (ROOT/"design/cases").glob("D*.md")}
    if not {row["id"] for row in designs}.issubset(cases) or any(
        not (ROOT/"design/rubrics"/(case+".csv")).is_file() for case in cases
    ):
        raise ValueError("Incomplete locally available design cases")
    mock = read_json(ROOT/"mock/rounds/inventory.json")
    for round_no in range(1,6):
        tasks = [x for x in mock if x["round"] == round_no]
        if len(tasks)!=4 or sum(x["points"] for x in tasks)!=100:
            raise ValueError(f"Invalid mock round {round_no}")
        if any(sum(w for _,w in task["criteria"])!=task["points"] for task in tasks):
            raise ValueError("Invalid task weights")
    if (unique(questions),unique(challenges),len(cases))!=(260,35,12) or Counter(x["difficulty"] for x in questions)!={"F":65,"I":117,"A":78}:
        raise ValueError("Final inventory mismatch")
    if any(not x.get("answer") for x in questions) or sorted(x["number"] for x in questions)!=list(range(1,261)):raise ValueError("Question answer/number mismatch")
    def has_followup(x):
        f=x.get("follow_up",[])
        return any(s.lower().startswith(("follow-up:", "follow-up question:")) for s in f) and any(s.lower().startswith("expected answer:") for s in f)
    advanced=sum(x["difficulty"]=="A" and has_followup(x) for x in questions)
    if advanced!=78:raise ValueError("Advanced follow-up and worked-answer coverage mismatch")
    return {
        "advanced_questions_with_followup_and_answer": advanced,
        "questions_with_followup_and_answer":sum(map(has_followup,questions)),
        "integrity": "passed_for_checked_local_artifacts",
        "available_unique_interview_questions": unique(questions),
        "local_question_difficulty": dict(Counter(x["difficulty"] for x in questions)),
        "available_unique_coding_challenges": unique(challenges),
        "available_design_cases": len(cases),
        "available_mock_interviews": 5,
        "editorial_targets": {"questions": 260, "challenges": 35, "designs": 12, "mocks":5},
        "inventory_reconciliation": "complete_if_counts_match; runtime gates are separate",
        "production_approved": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
