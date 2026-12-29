import argparse

from eaep.retrieval.embed import normalize_rows

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256


class MiniLMEmbedder:
    def __init__(self, local_files_only=True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_id = f"{MODEL}@{REVISION}:mean:l2:tokens{MAX_TOKENS}"
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, local_files_only=local_files_only,
            trust_remote_code=False
        )
        self.model = AutoModel.from_pretrained(
            MODEL, revision=REVISION, local_files_only=local_files_only,
            trust_remote_code=False, use_safetensors=True
        ).to("cpu").eval()

    def encode(self, texts):
        pieces = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer(
                texts[start:start+16], padding=True, truncation=True,
                max_length=MAX_TOKENS, return_tensors="pt"
            )
            with self.torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            pieces.append(pooled.cpu().numpy())
        if not pieces:
            raise ValueError("No input texts")
        import numpy as np
        return normalize_rows(np.concatenate(pieces, axis=0))


if __name__ == "__main__":
    import torch
    import faiss
    from eaep.retrieval.documents import load_documents, chunk_document
    from eaep.retrieval.faiss_index import TenantFlatIndex

    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    embedder = MiniLMEmbedder(local_files_only=not args.download)
    chunks = [c for d in load_documents() if d.tenant_id == "t1" for c in chunk_document(d)]
    vectors = embedder.encode([c.text for c in chunks])
    index = TenantFlatIndex("t1", chunks, vectors, embedder.model_id)
    query = embedder.encode(["account access password reset"])
    print("model", embedder.model_id, "dimensions", vectors.shape)
    for hit in index.search(query, "t1", embedder.model_id):
        print(hit.chunk.chunk_id, round(hit.score, 4))
