import json
from pathlib import Path
from math import log2
from hashlib import sha256
from statistics import mean

from eaep.retrieval.documents import load_documents
from eaep.retrieval.hybrid import HybridRetriever
from eaep.retrieval.minilm import MiniLMEmbedder


def ranking_metrics(ranked_ids, relevant_ids, k=3):
    if k < 1 or not relevant_ids:
        raise ValueError("Positive k and nonempty relevance judgments required")
    ranked = list(dict.fromkeys(ranked_ids))[:k]
    relevant = set(relevant_ids)
    hits = [int(cid in relevant) for cid in ranked]
    dcg = sum(hit / log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant),
        "mrr": next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0),
        "ndcg": dcg / ideal
    }


def citation_membership(citations, retrieved_ids):
    if not citations:
        return None
    evidence = set(retrieved_ids)
    return sum(cid in evidence for cid in citations) / len(citations)


def read_cases(filename):
    path = Path(filename)
    payload = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if (manifest["schema_version"] != 1 or
            manifest["sha256"] != sha256(payload).hexdigest() or
            manifest["rows"] != len(payload.splitlines())):
        raise ValueError("Evaluation dataset manifest mismatch")
    return [json.loads(line) for line in payload.splitlines()]


def evaluate():
    import torch
    torch.set_num_threads(1)
    docs = load_documents()
    embedder = MiniLMEmbedder()
    cache = {}
    rankings = {}
    examples = []
    for case in read_cases("datasets/golden_retrieval.jsonl"):
        key = (case["tenant_id"], tuple(sorted(case["allowed_ids"])))
        if key not in cache:
            cache[key] = HybridRetriever(key[0], key[1], docs, embedder)
        retriever = cache[key]
        assert set(case["relevant_ids"]) <= set(retriever.chunks)
        outputs = retriever.rank(case["query"], candidate_k=10, dense_floor=0.20)
        row = {"case_id": case["case_id"], "rankings": {name: ids[:3] for name, ids in outputs.items()}}
        examples.append(row)
        for name, ids in outputs.items():
            state = rankings.setdefault(name, {"answerable": [], "no_evidence": []})
            assert set(ids) <= set(retriever.chunks)
            if case["relevant_ids"]:
                state["answerable"].append(ranking_metrics(ids, case["relevant_ids"]))
            else:
                state["no_evidence"].append(not ids)
    scores = {
        name: {
            **{metric: mean(x[metric] for x in state["answerable"])
               for metric in ("precision", "recall", "mrr", "ndcg")},
            "empty_candidate_rate_unanswerable": mean(state["no_evidence"])
        }
        for name, state in rankings.items()
    }
    grounding = [
        {"case_id": c["case_id"],
         "citation_membership": citation_membership(c["citation_ids"], c["retrieved_ids"]),
         "judged_supported": c["judged_supported"]}
        for c in read_cases("datasets/grounding_evaluation.jsonl")
    ]
    return {
        "model_id": embedder.model_id, "k": 3, "candidate_k": 10,
        "dense_floor": 0.20, "answerable_cases": 7, "unanswerable_cases": 2,
        "scores": scores, "rankings": examples, "grounding": grounding,
        "fixture_only": True, "live_generation_executed": False
    }


if __name__ == "__main__":
    report = evaluate()
    Path("reports/retrieval_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("scores", "grounding")}, indent=2))
