from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eaep.generate_data import validate_dataset

FEATURES = ["text", "age_hours", "retries"]
SEED = 17


def load_ticket_split(path=Path("datasets/tickets.jsonl")):
    rows = validate_dataset(path)
    data = pd.DataFrame([row.model_dump() for row in rows])
    return train_test_split(
        data[FEATURES], data["is_urgent"],
        test_size=0.2, random_state=SEED,
        stratify=data["is_urgent"]
    )


def make_classifier(model):
    features = ColumnTransformer([
        ("text", TfidfVectorizer(), "text"),
        ("numbers", StandardScaler(), ["age_hours", "retries"])
    ], sparse_threshold=0.0)
    return make_pipeline(features, model)


def classification_challenge(X_dev, y_dev):
    from xgboost import XGBClassifier

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25,
        random_state=SEED, stratify=y_dev
    )
    candidates = {
        "logistic": LogisticRegression(max_iter=1000, random_state=SEED),
        "forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=SEED, n_jobs=1
        ),
        "xgboost": XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=SEED, n_jobs=1
        )
    }
    scores = {}
    for name, model in candidates.items():
        pipeline = make_classifier(model)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)
        scores[name] = f1_score(y_val, predictions, average="macro")
    return scores


def regression_challenge():
    rng = np.random.default_rng(SEED)
    ages = rng.uniform(0, 72, 200)
    retries = rng.integers(0, 6, 200)
    X = np.column_stack([ages, retries])
    y = np.maximum(0, 30 + 0.8 * ages + 5 * retries +
                   rng.normal(0, 4, 200))
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=SEED
    )
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    baseline = DummyRegressor(strategy="median")
    results = {}
    for name, model in [("median", baseline), ("ridge", ridge)]:
        model.fit(X_train, y_train)
        results[name] = mean_absolute_error(y_val, model.predict(X_val))
    return results


def clustering_challenge(X_dev):
    values = X_dev[["age_hours", "retries"]]
    scaled = StandardScaler().fit_transform(values)
    model = KMeans(n_clusters=3, n_init=10, random_state=SEED)
    labels = model.fit_predict(scaled)
    return labels, silhouette_score(scaled, labels)


if __name__ == "__main__":
    X_dev, _, y_dev, _ = load_ticket_split()
    print("classification_validation_macro_f1", classification_challenge(X_dev, y_dev))
    print("regression_validation_mae", regression_challenge())
    labels, silhouette = clustering_challenge(X_dev)
    print("cluster_counts", np.bincount(labels), "silhouette", silhouette)
