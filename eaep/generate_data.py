import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from eaep.contracts import TicketRecord

ISSUES = (
    ("Cannot access account", 0.30),
    ("Billing statement question", 0.10),
    ("Application request failed", 0.25),
    ("Password reset request", 0.12),
    ("Service unavailable", 0.40),
)

def generate_tickets(count: int, seed: int) -> list[TicketRecord]:
    if count < 1:
        raise ValueError("count must be positive")

    rng = random.Random(seed)
    records = []
    for i in range(count):
        text, base_risk = rng.choice(ISSUES)
        age = round(rng.uniform(0, 72), 2)
        retries = rng.randrange(6)
        risk = min(0.95, base_risk + 0.005 * age + 0.05 * retries)

        records.append(TicketRecord(
            tenant_id=f"t{i % 3 + 1}",
            ticket_id=f"T-{i // 3 + 1:05d}",
            text=text,
            status=rng.choice(("open", "pending")),
            age_hours=age,
            retries=retries,
            is_urgent=int(rng.random() < risk),
        ))

    return records

def write_dataset(path: Path, count: int = 600, seed: int = 17) -> dict:
    records = generate_tickets(count, seed)
    payload = ("\n".join(r.model_dump_json() for r in records) + "\n").encode("utf-8")

    manifest = {
        "schema_version": 1,
        "seed": seed,
        "rows": len(records),
        "sha256": sha256(payload).hexdigest(),
        "class_counts": dict(sorted(Counter(str(r.is_urgent) for r in records).items())),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest

def validate_dataset(path: Path) -> list[TicketRecord]:
    manifest = json.loads(
        path.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    payload = path.read_bytes()
    if manifest["schema_version"] != 1 or sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("Dataset version or checksum mismatch")

    records = [TicketRecord.model_validate_json(line) for line in payload.splitlines()]
    keys = {(r.tenant_id, r.ticket_id) for r in records}
    counts = dict(Counter(str(r.is_urgent) for r in records))
    if len(records) != manifest["rows"] or len(keys) != len(records) or counts != manifest["class_counts"]:
        raise ValueError("Dataset count, key, or class distribution mismatch")
    return records

if __name__ == "__main__":
    path = Path("datasets/tickets.jsonl")
    manifest = write_dataset(path)
    validate_dataset(path)
    print(json.dumps(manifest, indent=2))
