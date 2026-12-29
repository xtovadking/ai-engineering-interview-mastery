import json
from hashlib import sha256
from pathlib import Path

import torch

from eaep.contracts import TicketInput
from eaep.ml.predict import TicketPrediction
from eaep.deep.transformer import (
    TicketGRUClassifier, TicketTransformer, encode_texts
)


def load_candidate(path: Path):
    """Load only a locally generated trusted candidate artifact."""
    metadata = json.loads(path.with_suffix(".json").read_text())
    if sha256(path.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Candidate checksum mismatch")
    if metadata["architecture"] == "gru":
        model = TicketGRUClassifier(len(metadata["vocabulary"]))
    elif metadata["architecture"] == "transformer":
        model = TicketTransformer(len(metadata["vocabulary"]), metadata["max_length"])
    else:
        raise ValueError("Unsupported architecture")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, metadata


def score_ticket(ticket: TicketInput, model, metadata) -> TicketPrediction:
    if ticket.status == "closed":
        raise ValueError("Closed tickets are outside the scoring domain")
    ids, lengths = encode_texts(
        [ticket.text], metadata["vocabulary"], metadata["max_length"]
    )
    data = ticket.model_dump()
    numeric = torch.tensor([[
        data[name] for name in metadata["numeric_features"]
    ]], dtype=torch.float64)
    numeric = ((numeric - torch.tensor(metadata["mean"], dtype=torch.float64)) /
               torch.tensor(metadata["scale"], dtype=torch.float64)).float()
    with torch.no_grad():
        probability = float(model(ids, lengths, numeric).softmax(dim=-1)[0, 1])
    return TicketPrediction(
        tenant_id=ticket.tenant_id,
        ticket_id=ticket.ticket_id,
        urgency_probability=probability,
        predicted_urgent=probability >= metadata["threshold"],
        model_version=metadata["model_version"]
    )
