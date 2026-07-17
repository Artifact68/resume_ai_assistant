from __future__ import annotations

import hashlib
import math
from typing import Iterable


class EmbeddingModel:
    """Sentence-transformers wrapper with deterministic fallback for tests/MVP demos."""

    def __init__(self, model_name: str, fallback_size: int = 384) -> None:
        self.model_name = model_name
        self._model = None
        self._fallback_size = fallback_size

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def vector_size(self) -> int:
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return self._fallback_size

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None

    def encode(self, texts: Iterable[str]) -> list[list[float]]:
        values = list(texts)
        self.load()
        if self._model is not None:
            vectors = self._model.encode(values, normalize_embeddings=True).tolist()
            return [[float(x) for x in vector] for vector in vectors]
        return [self._hash_embedding(text) for text in values]

    def _hash_embedding(self, text: str) -> list[float]:
        vector = [0.0] * self._fallback_size
        for token in text.casefold().split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._fallback_size
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[idx] += sign
        norm = math.sqrt(sum(item * item for item in vector)) or 1.0
        return [item / norm for item in vector]
