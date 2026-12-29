import re
import torch
from torch import nn

from challenges.torch.attention import sinusoidal_positions

MAX_LENGTH = 16


def words(text):
    return re.findall(r"\w+", text.casefold())


def build_vocabulary(texts):
    vocab = {"<pad>": 0, "<unk>": 1}
    for token in sorted({token for text in texts for token in words(text)}):
        vocab[token] = len(vocab)
    return vocab


def encode_texts(texts, vocab, max_length=MAX_LENGTH):
    if max_length < 1:
        raise ValueError("max_length must be positive")
    rows, lengths = [], []
    for text in texts:
        ids = [vocab.get(t, 1) for t in words(text)][:max_length] or [1]
        lengths.append(len(ids))
        rows.append(ids + [0] * (max_length - len(ids)))
    return torch.tensor(rows, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


class TicketGRUClassifier(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 16, batch_first=True)
        self.classifier = nn.Linear(18, 2)

    def forward(self, token_ids, lengths, numeric):
        embeddings = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return self.classifier(torch.cat([hidden[-1], numeric], dim=1))


class TicketTransformer(nn.Module):
    def __init__(self, vocabulary_size, max_length=MAX_LENGTH):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
        self.register_buffer("positions", sinusoidal_positions(max_length, 16))
        layer = nn.TransformerEncoderLayer(
            d_model=16, nhead=4, dim_feedforward=32,
            dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=1, enable_nested_tensor=False
        )
        self.classifier = nn.Linear(18, 2)

    def forward(self, token_ids, lengths, numeric):
        padding = token_ids.eq(0)
        if padding.all(dim=1).any():
            raise ValueError("Every sequence requires a valid token")
        features = self.embedding(token_ids) + self.positions[:token_ids.size(1)]
        encoded = self.encoder(features, src_key_padding_mask=padding)
        pooled = encoded.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / (~padding).sum(dim=1, keepdim=True)
        return self.classifier(torch.cat([pooled, numeric], dim=1))
