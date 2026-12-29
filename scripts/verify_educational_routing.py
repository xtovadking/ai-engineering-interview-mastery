"""Release exercise: verify real measured qualification failure and safe fallback.

This is NOT the positive model-qualification gate. The latter remains unchanged
in .github/workflows/stabilization.yml. No model may be promoted by this check.
Run only after actual stabilization training and both benchmarks in a disposable copy.
"""
import hashlib
import json
import math
from pathlib import Path

from eaep.contracts import TicketInput
from eaep.optimization.release import assess
from eaep.optimization.release_demo import route_ticket
from eaep.optimization.stability_data import data_identity

COUNTS = {"train": 64, "validation": 8, "test": 8,
          "stability_holdout": 16, "final_holdout": 12, "release_holdout": 12}

def read(path):
    return json.loads(Path(path).read_text())

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def verify():
    training = read("reports/adaptation.json")
    require(training["training_profile"] == "stabilization-v1" and training["updates"] == 80,
            "Actual fixed training profile required")
    require(training["split_counts"] == COUNTS and training["stability_data_sha256"] == data_identity(),
            "Training fixture identity mismatch")
    require(0 < training["trainable"] < training["total"], "Training parameter count invalid")
    policy = read("eaep/optimization/release_policy.json")
    require(policy["heldout_accuracy_floor"] == policy["heldout_review_recall_floor"] == .75
            and policy["validation_accuracy_floor"] == .75 and not policy["production_approved"],
            "Original quality thresholds must remain unchanged")
    manifest = read("reports/benchmark_manifest.json")
    expected = {f"reports/benchmark_{v}.json" for v in ("fp32", "int8")}
    require(set(manifest["files"]) == expected, "Both measured benchmarks required")
    for path, digest in manifest["files"].items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest,
                "Benchmark evidence integrity mismatch")
    fp32, int8 = (read(f"reports/benchmark_{v}.json") for v in ("fp32", "int8"))
    require(fp32["input_dtype"] == int8["input_dtype"] == "float32"
            and fp32["quantized_linear_layers"] == 0 < int8["quantized_linear_layers"],
            "Expected measured FP32 and actual INT8 variants")
    require(int8["serialized_state_bytes"] < fp32["serialized_state_bytes"]
            and len(int8["quantized_module_names"]) == int8["quantized_linear_layers"]
            and len(int8["validation_quantization_trials"]) >= 12,
            "Selective quantization evidence missing")
    for r in (fp32, int8):
        require(r["peak_process_rss_bytes"] > 0 and r["batch1_cached_p50_ms"] > 0
                and r["cached_uncached_agree"] and not r["production_approved"],
                "Actual measured operational evidence required")
        for key, count in (("heldout", 8), ("validation", 8),
                           ("stability_holdout", 16), ("final_holdout", 12), ("release_holdout", 12)):
            require(r[key]["rows"] == count and all(math.isfinite(r[key][m])
                    and 0 <= r[key][m] <= 1 for m in ("accuracy", "review_recall")),
                    f"Missing or invalid measured quality: {key}")
    result = assess()
    require(result["active"] is None and result["production_approved"] is False
            and all(not r["qualified"] and
                    "release_holdout_heldout_review_recall_below_floor" in r["reasons"]
                    for r in result["candidates"].values()),
            "Frozen teaching fixture must demonstrate both measured rejections; "
            "an unexpected different outcome requires review, not forced rejection")
    def forbidden_scorer(_):
        raise AssertionError("Rejected model must not be invoked")
    # A spy records invocation independently of route_ticket's error handling.
    calls = []
    def scorer(text):
        calls.append(text)
        return forbidden_scorer(text)
    ticket = TicketInput(tenant_id="t1", ticket_id="EDU-REVIEW", text="Please send my invoice",
                         status="open", age_hours=1, retries=0)
    fallback = route_ticket(ticket, result, scorer)
    require(not calls and fallback["source"] == "manual_review"
            and fallback["reason"] == "no_qualified_local_model"
            and fallback["assessment"]["requires_review"] is True
            and fallback["assessment"]["tenant_id"] == ticket.tenant_id
            and fallback["assessment"]["ticket_id"] == ticket.ticket_id,
            "Rejected model was invoked or safe manual-review fallback failed")
    evidence = {"scope": "educational_fail_closed_exercise_only",
                "model_quality_qualification": "failed", "model_promotion": False,
                "educational_rejection_check": "passed", "production_approved": False,
                "training": training,
                "quality": {v: {s: r[s] for s in ("heldout", "validation",
                          "stability_holdout", "final_holdout", "release_holdout")}
                          for v,r in (("fp32", fp32), ("int8", int8))},
                "release": result, "fallback": fallback}
    Path("reports/educational_routing_gate.json").write_text(json.dumps(evidence, indent=2)+"\n")
    return evidence

if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
