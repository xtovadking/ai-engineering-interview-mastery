import math
import torch


def scaled_attention(query, key, value, allowed=None):
    """Teaching implementation: mask True means allowed; reject empty rows."""
    scores = query @ key.transpose(-2, -1)
    scores = scores / math.sqrt(query.size(-1))

    if allowed is not None:
        allowed = torch.broadcast_to(allowed.bool(), scores.shape)
        if not allowed.any(dim=-1).all():
            raise ValueError("Every query must have an allowed key")
        scores = scores.masked_fill(~allowed, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


def sinusoidal_positions(length, dimension):
    if dimension <= 0 or dimension % 2:
        raise ValueError("Use a positive even embedding dimension")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, dimension, 2, dtype=torch.float32)
        * (-math.log(10000.0) / dimension)
    )
    encoding = torch.zeros(length, dimension)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    encoding[:, 1::2] = torch.cos(positions * frequencies)
    return encoding


def merge_pair(tokens, pair):
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
            result.append(tokens[i] + tokens[i+1])
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def toy_bpe(word, merges):
    """Fixed illustrative merge list, not a trained production tokenizer."""
    tokens = list(word)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    return tokens


def attention_demo():
    query = torch.tensor([[1., 0.]])
    key = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    value = torch.tensor([[2., 0.], [0., 2.], [4., 4.]])
    return scaled_attention(query, key, value)


if __name__ == "__main__":
    torch.set_num_threads(1)
    context, weights = attention_demo()
    print("weights:", weights)
    print("context:", context)
    tokens = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    causal = torch.ones(3, 3, dtype=torch.bool).tril()
    out, weights = scaled_attention(tokens, tokens, tokens, causal)
    print("causal weights:", weights)
    print("positional encoding:", sinusoidal_positions(3, 4))
    print("illustrative BPE:", toy_bpe("lower", [("l", "o"), ("lo", "w")]))
