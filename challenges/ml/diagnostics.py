from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from challenges.ml.modeling import SEED, load_ticket_split, make_classifier


def compare_training_validation(X_dev, y_dev):
    pipeline = make_classifier(LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=SEED
    ))
    scores = cross_validate(
        pipeline, X_dev, y_dev,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="f1_macro", return_train_score=True
    )
    return float(scores["train_score"].mean()), float(scores["test_score"].mean())


if __name__ == "__main__":
    X_dev, _, y_dev, _ = load_ticket_split()
    print("Mean training and validation macro F1:",
          compare_training_validation(X_dev, y_dev))
