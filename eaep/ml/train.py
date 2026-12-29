import json
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from challenges.ml.modeling import FEATURES, SEED, load_ticket_split, make_classifier
from challenges.ml.evaluation import calibrated_oof, choose_threshold, evaluate_threshold

MODEL_VERSION = "ticket-urgency-v1"
MIN_RECALL = 0.85


def train_candidate(dataset=Path("datasets/tickets.jsonl"),
                    model_dir=Path("artifacts/ml"),
                    report_path=Path("reports/ml_baseline.json")):
    X_dev, X_test, y_dev, y_test = load_ticket_split(dataset)

    # Select the threshold using development data only.
    oof = calibrated_oof(X_dev, y_dev)
    threshold = choose_threshold(y_dev, oof, MIN_RECALL)
    base = make_classifier(LogisticRegression(
        max_iter=1000, random_state=SEED
    ))
    candidate = CalibratedClassifierCV(
        estimator=base, method="sigmoid",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED)
    )
    candidate.fit(X_dev, y_dev)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_dev, y_dev)

    # The specification and threshold are frozen before test evaluation.
    probabilities = candidate.predict_proba(X_test)[:, 1]
    metrics = evaluate_threshold(y_test, probabilities, threshold)
    default_metrics = evaluate_threshold(y_test, probabilities, 0.5)
    dummy_metrics = evaluate_threshold(
        y_test, dummy.predict(X_test), 0.5
    )
    gate = (metrics["recall"] >= MIN_RECALL
            and metrics["macro_f1"] > dummy_metrics["macro_f1"])

    manifest = json.loads(dataset.with_suffix(".manifest.json").read_text())
    bundle = {
        "model": candidate,
        "model_version": MODEL_VERSION,
        "features": FEATURES,
        "threshold": threshold,
        "dataset_sha256": manifest["sha256"],
        "fixture_gate_passed": gate,
        "production_approved": False
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f"{MODEL_VERSION}.candidate.joblib"
    joblib.dump(bundle, artifact)
    report = {
        "model_version": MODEL_VERSION,
        "model": "sigmoid-calibrated logistic regression",
        "dataset_sha256": manifest["sha256"],
        "seed": SEED,
        "development_rows": len(X_dev),
        "test_rows": len(X_test),
        "features": FEATURES,
        "threshold": threshold,
        "minimum_recall": MIN_RECALL,
        "held_out_metrics": metrics,
        "held_out_default_metrics": default_metrics,
        "held_out_dummy_metrics": dummy_metrics,
        "held_out_brier": brier_score_loss(y_test, probabilities),
        "fixture_gate_passed": gate,
        "production_approved": False,
        "artifact": artifact.name,
        "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
        "dependencies": {name: version(name) for name in
                         ("scikit-learn", "numpy", "pandas", "joblib")}
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(train_candidate(), indent=2))
