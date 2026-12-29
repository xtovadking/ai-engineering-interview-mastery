import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from challenges.ml.modeling import SEED, load_ticket_split
from challenges.ml.evaluation import choose_threshold, evaluate_threshold
from eaep.deep.transformer import (
    MAX_LENGTH, build_vocabulary, encode_texts,
    TicketGRUClassifier, TicketTransformer
)

NUMERIC = ["age_hours", "retries"]
MIN_RECALL = 0.85
EPOCHS = 20


def tensors(frame, labels, vocab, scaler):
    ids, lengths = encode_texts(frame["text"], vocab)
    numeric = torch.tensor(scaler.transform(frame[NUMERIC]), dtype=torch.float32)
    targets = torch.tensor(labels.to_numpy(), dtype=torch.long)
    return ids, lengths, numeric, targets


def train_epoch(model, batches, optimizer, criterion):
    model.train()
    total, count = 0.0, 0
    for ids, lengths, numeric, labels in batches:
        optimizer.zero_grad()
        logits = model(ids, lengths, numeric)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


def probabilities(model, inputs):
    model.eval()
    with torch.no_grad():
        return model(*inputs[:3]).softmax(dim=-1)[:, 1].numpy()


def train_models(dataset=Path("datasets/tickets.jsonl"),
                 model_dir=Path("artifacts/deep"),
                 report_path=Path("reports/deep_eval.json")):
    torch.set_num_threads(1)
    X_dev, X_test, y_dev, y_test = load_ticket_split(dataset)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED, stratify=y_dev
    )
    vocab = build_vocabulary(X_train["text"])
    scaler = StandardScaler().fit(X_train[NUMERIC])
    train_data = tensors(X_train, y_train, vocab, scaler)
    val_data = tensors(X_val, y_val, vocab, scaler)
    test_data = tensors(X_test, y_test, vocab, scaler)

    manifest = json.loads(dataset.with_suffix(".manifest.json").read_text())
    report = {
        "dataset_sha256": manifest["sha256"],
        "seed": SEED,
        "training_rows": len(X_train),
        "development_validation_rows": len(X_val),
        "reserved_test_rows": len(X_test),
        "vocabulary_size": len(vocab),
        "max_length": MAX_LENGTH,
        "torch": torch.__version__,
        "minimum_recall": MIN_RECALL,
        "epochs": EPOCHS,
        "production_approved": False,
        "models": {}
    }
    model_dir.mkdir(parents=True, exist_ok=True)

    for name, architecture in (
        ("gru", TicketGRUClassifier), ("transformer", TicketTransformer)
    ):
        torch.manual_seed(SEED)
        model = architecture(len(vocab))
        batches = DataLoader(
            TensorDataset(*train_data), batch_size=32, shuffle=True,
            generator=torch.Generator().manual_seed(SEED)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        history = [
            train_epoch(model, batches, optimizer, criterion) for _ in range(EPOCHS)
        ]

        # Threshold tuned on development validation only; weights then frozen.
        val_prob = probabilities(model, val_data)
        threshold = choose_threshold(y_val, val_prob, MIN_RECALL)
        val_metrics = evaluate_threshold(y_val, val_prob, threshold)

        test_prob = probabilities(model, test_data)
        metrics = evaluate_threshold(y_test, test_prob, threshold)
        default_metrics = evaluate_threshold(y_test, test_prob, 0.5)
        artifact = model_dir / f"ticket-{name}-v1.candidate.pt"
        torch.save(model.state_dict(), artifact)
        metadata = {
            "architecture": name, "model_version": f"ticket-{name}-v1",
            "dataset_sha256": manifest["sha256"],
            "vocabulary": vocab, "max_length": MAX_LENGTH,
            "numeric_features": NUMERIC,
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "threshold": threshold, "torch": torch.__version__,
            "production_approved": False,
            "artifact_sha256": sha256(artifact.read_bytes()).hexdigest()
        }
        artifact.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        report["models"][name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "first_loss": history[0], "last_loss": history[-1],
            "threshold": threshold, "validation_metrics": val_metrics,
            "held_out_metrics": metrics,
            "held_out_default_metrics": default_metrics,
            "held_out_brier": brier_score_loss(y_test, test_prob),
            "fixture_recall_target_met": metrics["recall"] >= MIN_RECALL,
            "artifact": artifact.name,
            "artifact_sha256": metadata["artifact_sha256"]
        }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(train_models(), indent=2))
