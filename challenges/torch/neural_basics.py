import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from challenges.ml.modeling import SEED, load_ticket_split


def cnn_shape():
    images = torch.zeros(8, 3, 32, 32)
    layer = nn.Conv2d(3, 16, kernel_size=3, padding=1)
    return tuple(layer(images).shape)


def tensor_gradients():
    features = torch.tensor([[2., 3.], [4., 1.]])
    weights = torch.zeros((2, 1), requires_grad=True)
    labels = torch.tensor([[0.], [1.]])
    logits = features @ weights
    loss = nn.BCEWithLogitsLoss()(logits, labels)
    loss.backward()
    return float(loss.detach()), weights.grad.detach().clone()


class TicketMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, features):
        return self.network(features)


def train_epoch(model, batches, optimizer, criterion):
    model.train()
    total_loss = 0.0
    count = 0
    for features, labels in batches:
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count


def train_mlp():
    torch.manual_seed(SEED)
    X_dev, _, y_dev, _ = load_ticket_split()
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev[["age_hours", "retries"]], y_dev,
        test_size=0.25, random_state=SEED, stratify=y_dev
    )
    scaler = StandardScaler()
    train_x = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
    val_x = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
    train_y = torch.tensor(y_train.to_numpy(), dtype=torch.long)
    batches = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=32, shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )
    model = TicketMLP()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.01, weight_decay=0.01
    )
    criterion = nn.CrossEntropyLoss()
    history = [
        train_epoch(model, batches, optimizer, criterion)
        for _ in range(20)
    ]
    model.eval()
    with torch.no_grad():
        predicted = model(val_x).argmax(dim=1).numpy()
    return model, scaler, history, f1_score(y_val, predicted, average="macro")


class TicketGRU(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim=8, hidden_dim=16):
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dim, padding_idx=0
        )
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, batch_first=True
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, token_ids, lengths):
        embeddings = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embeddings, lengths.cpu(), batch_first=True,
            enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


def sequence_challenge():
    torch.manual_seed(SEED)
    model = TicketGRU(vocabulary_size=6)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long)
    lengths = torch.tensor([3, 2], dtype=torch.long)
    labels = torch.tensor([1, 0], dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    logits = model(tokens, lengths)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    optimizer.step()
    return model, logits.detach(), float(loss.detach())


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("torch", torch.__version__, "CUDA available", torch.cuda.is_available())
    print("CNN output shape", cnn_shape())
    loss, gradient = tensor_gradients()
    print("tensor loss", loss, "gradient", gradient.flatten().tolist())
    _, _, history, score = train_mlp()
    print("MLP first and final training losses", history[0], history[-1],
          "development validation macro F1", score)
    _, logits, loss = sequence_challenge()
    print("GRU shape", list(logits.shape), "one-batch loss", loss)
