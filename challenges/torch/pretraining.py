import torch
from torch.nn import functional as F


def causal_language_model_loss(logits, input_ids):
    """Unpadded example; logits must already come from a causal model."""
    shifted_logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    return F.cross_entropy(
        shifted_logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1)
    )


if __name__ == "__main__":
    input_ids = torch.tensor([[1, 2, 3, 4]])
    logits = torch.zeros(1, 4, 6, requires_grad=True)
    loss = causal_language_model_loss(logits, input_ids)
    loss.backward()
    print("shifted targets:", input_ids[:, 1:].tolist())
    print("uniform-logit loss:", loss.item())
