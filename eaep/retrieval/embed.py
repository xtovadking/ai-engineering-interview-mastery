import json
from hashlib import sha256
import numpy as np
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_rows(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite 2-D vectors")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Cannot normalize zero or non-finite vector")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


class LocalLSAEmbedder:
    """Offline lexical-derived dense baseline; not a pretrained model."""
    def __init__(self, dimension=4):
        self.model_id = None
        self.dimension = dimension
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.projection = TruncatedSVD(n_components=dimension, random_state=17)

    def fit(self, texts):
        texts = list(texts)
        matrix = self.vectorizer.fit_transform(texts)
        if self.projection.n_components > min(matrix.shape):
            raise ValueError("Not enough training documents or features for dimension")
        self.projection.fit(matrix)
        fingerprint = sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        self.model_id = f"lsa-tfidf-v1:d{self.dimension}:sklearn-{sklearn.__version__}:{fingerprint}"
        return self

    def encode(self, texts):
        matrix = self.vectorizer.transform(texts)
        return normalize_rows(self.projection.transform(matrix))
