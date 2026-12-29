import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from challenges.ml.modeling import SEED, load_ticket_split, make_classifier


def calibrated_oof(X_dev, y_dev):
    base = make_classifier(LogisticRegression(max_iter=1000, random_state=SEED))
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    model = CalibratedClassifierCV(
        estimator=base, method="sigmoid", cv=inner
    )
    return cross_val_predict(
        model, X_dev, y_dev, cv=outer, method="predict_proba"
    )[:, 1]


def choose_threshold(y, probabilities, minimum_recall=0.85):
    y = np.asarray(y)
    probabilities = np.asarray(probabilities)
    candidates = []
    for threshold in np.linspace(0, 1, 101):
        predicted = (probabilities >= threshold).astype(int)
        recall = recall_score(y, predicted, zero_division=0)
        if recall >= minimum_recall:
            precision = precision_score(y, predicted, zero_division=0)
            candidates.append((precision, recall, float(threshold)))
    if not candidates:
        raise ValueError("No threshold meets the recall requirement")
    return max(candidates)[2]


def evaluate_threshold(y, probabilities, threshold):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist()
    }


def error_slices(X, y, probabilities, threshold):
    audit = pd.DataFrame({
        "retry_group": np.where(X["retries"].to_numpy() >= 3,
                                "3 or more", "0 to 2"),
        "actual": np.asarray(y),
        "predicted": (np.asarray(probabilities) >= threshold).astype(int)
    })
    audit["false_negative"] = (
        audit["actual"].eq(1) & audit["predicted"].eq(0)
    )
    return audit.groupby("retry_group").agg(
        tickets=("actual", "size"),
        urgent=("actual", "sum"),
        missed_urgent=("false_negative", "sum")
    )


if __name__ == "__main__":
    X_dev, _, y_dev, _ = load_ticket_split()
    probabilities = calibrated_oof(X_dev, y_dev)
    print("development_oof_brier", brier_score_loss(y_dev, probabilities))
    threshold = choose_threshold(y_dev, probabilities)
    print("default", evaluate_threshold(y_dev, probabilities, 0.5))
    print("selected", threshold, evaluate_threshold(y_dev, probabilities, threshold))
    print(error_slices(X_dev, y_dev, probabilities, threshold))
