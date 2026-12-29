"""Predeclared synthetic training extension and independent-from-training fixture.

The historical 40-row dataset and its original splits remain byte-for-byte intact.
The new holdout was authored before any candidate execution; it is not an
independent human annotation or a production representative test.
"""
import hashlib
import json
from pathlib import Path

TRAIN = Path("datasets/adaptation_train_extension.jsonl")
HOLDOUT = Path("datasets/adaptation_stability_holdout.jsonl")
FINAL = Path("datasets/adaptation_final_holdout.jsonl")
RELEASE = Path("datasets/adaptation_release_holdout.jsonl")


def verified_rows(path, expected_split):
    data = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != manifest["rows"] or hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Stabilization data integrity mismatch")
    if not rows or any(row["split"] != expected_split or row["route"] not in ("routine", "review")
                       for row in rows):
        raise ValueError("Invalid stabilization split")
    if len({r["id"] for r in rows}) != len(rows) or len({r["text"].casefold().strip() for r in rows}) != len(rows):
        raise ValueError("Duplicate stabilization examples")
    return rows


def stabilization_splits(original):
    train = verified_rows(TRAIN, "train")
    holdout = verified_rows(HOLDOUT, "test")
    final = verified_rows(FINAL, "test")
    release = verified_rows(RELEASE, "test")
    combined = original + train + holdout + final + release
    if len({r["id"] for r in combined}) != len(combined) or len({r["text"].casefold().strip() for r in combined}) != len(combined):
        raise ValueError("Overlap across original and additional splits")
    result = {k: [r for r in original if r["split"] == k] for k in ("train", "validation", "test")}
    result["train"] += train
    result["stability_holdout"] = holdout
    result["final_holdout"] = final
    result["release_holdout"] = release
    return result


def data_identity():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (TRAIN, HOLDOUT, FINAL, RELEASE)}
