from __future__ import annotations

from app.rag.chunking import TextChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.qdrant_client import QdrantVectorStore


class VacancyRetriever:
    def __init__(self, embeddings: EmbeddingModel, store: QdrantVectorStore) -> None:
        self.embeddings = embeddings
        self.store = store

    @property
    def available(self) -> bool:
        return self.store.collection_exists() or self.store.available

    def index(self, chunks: list[TextChunk], recreate: bool = True, batch_size: int = 64) -> int:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than 0")
        if recreate:
            self.store.recreate_collection()
        if not chunks:
            return 0
        indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embeddings.encode([chunk.text for chunk in batch])
            self.store.upsert(batch, vectors, batch_size=batch_size)
            indexed += len(batch)
        return indexed

    def search(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        if not query.strip():
            return []
        vector = self.embeddings.encode([query])[0]
        hits = self.store.search(vector, top_k=top_k)
        result = []
        for hit in hits:
            text = str(hit.get("text") or "").strip()
            if len(text) < 40:
                continue
            result.append(
                {
                    "title": hit.get("title") or hit.get("name") or "",
                    "score": round(float(hit.get("score", 0.0)), 4),
                    "text": text,
                    "source": hit.get("data_source") or hit.get("source") or "",
                    "role_name": hit.get("role_name") or "",
                    "region_name": hit.get("region_name") or "",
                    "chunk_id": hit.get("chunk_id") or hit.get("id"),
                }
            )
        return result
