import json
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

IDENTIFIER = r"^[A-Za-z0-9_.-]+$"


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    tenant_id: str = Field(pattern=IDENTIFIER)
    document_id: str = Field(pattern=IDENTIFIER)
    revision: str = Field(pattern=IDENTIFIER)
    text: str = Field(min_length=1)


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    tenant_id: str
    document_id: str
    revision: str
    chunk_id: str
    word_start: int
    word_end: int
    text: str
    source_sha256: str
    text_sha256: str


def load_documents(path=Path("datasets/knowledge.jsonl")):
    payload = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if (manifest["schema_version"] != 1 or
            manifest["sha256"] != sha256(payload).hexdigest()):
        raise ValueError("Knowledge dataset checksum or version mismatch")
    docs = [Document.model_validate_json(line) for line in payload.splitlines()]
    keys = {(d.tenant_id, d.document_id, d.revision) for d in docs}
    if len(docs) != manifest["rows"] or len(keys) != len(docs):
        raise ValueError("Knowledge dataset count or document identity mismatch")
    return docs


def chunk_document(document: Document, max_words=30, overlap=5):
    if not 0 <= overlap < max_words:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size")
    words = document.text.split()
    chunks = []
    source_hash = sha256(document.text.encode("utf-8")).hexdigest()
    for start in range(0, len(words), max_words - overlap):
        end = min(start + max_words, len(words))
        text = " ".join(words[start:end])
        chunks.append(Chunk(
            tenant_id=document.tenant_id,
            document_id=document.document_id,
            revision=document.revision,
            chunk_id=f"{document.tenant_id}/{document.document_id}/{document.revision}/{start}-{end}",
            word_start=start, word_end=end, text=text,
            source_sha256=source_hash,
            text_sha256=sha256(text.encode("utf-8")).hexdigest()
        ))
        if end == len(words):
            break
    return chunks
