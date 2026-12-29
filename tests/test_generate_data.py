import json
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pydantic import ValidationError
from pathlib import Path
from eaep.generate_data import generate_tickets, validate_dataset, write_dataset

class TestGenerateData(unittest.TestCase):
    def test_reproducibility_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            one = write_dataset(a, count=600, seed=17)
            two = write_dataset(b, count=600, seed=17)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(one, two)
            records = validate_dataset(a)
            self.assertEqual(len(records), 600)
            self.assertEqual(len({(r.tenant_id, r.ticket_id) for r in records}), 600)
            self.assertEqual(Counter(r.tenant_id for r in records), {"t1": 200, "t2": 200, "t3": 200})
            self.assertEqual(set(r.is_urgent for r in records), {0, 1})

    def test_invalid_count(self):
        with self.assertRaises(ValueError):
            generate_tickets(0, 17)

    def test_tampered_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tickets.jsonl"
            write_dataset(path, 3, 17)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                validate_dataset(path)

    def test_duplicate_key_even_with_updated_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tickets.jsonl"
            manifest = write_dataset(path, 3, 17)
            first = path.read_bytes().splitlines()[0]
            payload = first + b"\n" + first + b"\n"
            path.write_bytes(payload)
            manifest["rows"] = 2
            manifest["sha256"] = sha256(payload).hexdigest()
            manifest["class_counts"] = {str(json.loads(first)["is_urgent"]): 2}
            path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "key"):
                validate_dataset(path)

    def test_invalid_schema_even_with_updated_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tickets.jsonl"
            manifest = write_dataset(path, 1, 17)
            record = json.loads(path.read_text())
            record["age_hours"] = -1
            payload = (json.dumps(record) + "\n").encode()
            path.write_bytes(payload)
            manifest["sha256"] = sha256(payload).hexdigest()
            path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValidationError):
                validate_dataset(path)
