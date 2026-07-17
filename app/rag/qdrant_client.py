from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from typing import Any, TypeVar

from app.rag.chunking import TextChunk

T = TypeVar("T")


def iter_batches(items: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    """Yield non-empty slices sized for Qdrant HTTP payload limits."""
    if batch_size < 1:
        raise ValueError("batch_size must be greater than 0")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


class QdrantVectorStore:
    def __init__(self, url: str, collection_name: str, vector_size: int) -> None:
        self.url = url
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._client = None
        self._memory: list[dict[str, Any]] = []

    def connect(self) -> bool:
        try:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self.url, timeout=5)
            self._client.get_collections()
            return True
        except Exception:
            self._client = None
            return False

    @property
    def available(self) -> bool:
        return self._client is not None or self.connect()

    def recreate_collection(self) -> None:
        if self.available and self._client is not None:
            from qdrant_client.models import Distance, VectorParams

            self._client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
        self._memory.clear()

    def collection_exists(self) -> bool:
        if self.available and self._client is not None:
            return self._client.collection_exists(self.collection_name)
        return bool(self._memory)

    def count(self) -> int:
        if self.available and self._client is not None and self.collection_exists():
            return int(self._client.count(self.collection_name, exact=True).count)
        return len(self._memory)

    def upsert(self, chunks: list[TextChunk], vectors: list[list[float]], batch_size: int = 64) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if self.available and self._client is not None:
            from qdrant_client.models import PointStruct

            pairs = list(zip(chunks, vectors, strict=True))
            for batch in iter_batches(pairs, batch_size):
                points = []
                for chunk, vector in batch:
                    payload = {**chunk.metadata, "text": chunk.text}
                    points.append(PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload))
                if points:
                    self._client.upsert(collection_name=self.collection_name, points=points)
            return
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._memory.append({"vector": vector, "payload": {**chunk.metadata, "text": chunk.text}})

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        if self.available and self._client is not None and self.collection_exists():
            return self._remote_search(query_vector=query_vector, top_k=top_k)
        return self._memory_search(query_vector=query_vector, top_k=top_k)

    def _remote_search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        """Run vector search across old and new qdrant-client APIs.

        Newer qdrant-client versions use `query_points` for vector search,
        while older versions expose `search`. Supporting both
        keeps the API endpoint from failing with AttributeError after dependency
        upgrades.
        """
        if self._client is None:
            return []

        if hasattr(self._client, "query_points"):
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            points = getattr(response, "points", response)
            return [self._format_point(point) for point in points]

        if hasattr(self._client, "search"):
            hits = self._client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
            )
            return [self._format_point(hit) for hit in hits]

        return []

    def _memory_search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        scored = []
        for item in self._memory:
            score = sum(a * b for a, b in zip(query_vector, item["vector"], strict=False))
            scored.append({"score": float(score), **item["payload"]})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]

    @staticmethod
    def _format_point(point: Any) -> dict[str, Any]:
        payload = getattr(point, "payload", None) or {}
        score = getattr(point, "score", 0.0) or 0.0
        return {"score": float(score), **payload}

    def status(self) -> dict[str, Any]:
        return {"collection_name": self.collection_name, "exists": self.collection_exists(), "vectors_count": self.count()}
