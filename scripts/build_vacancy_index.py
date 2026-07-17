from __future__ import annotations

import argparse

from app.core.config import get_settings
from app.rag.document_builder import load_vacancy_chunks
from app.rag.embeddings import EmbeddingModel
from app.rag.qdrant_client import QdrantVectorStore
from app.services.retriever import VacancyRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Qdrant vacancy index from CSV")
    parser.add_argument("--csv-path", default="data/raw/vacancies.csv")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--no-recreate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None, help="Number of chunks per embedding/upsert batch")
    args = parser.parse_args()

    settings = get_settings()
    chunks = load_vacancy_chunks(
        args.csv_path,
        limit=args.limit,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        min_size=settings.min_chunk_size,
    )
    embeddings = EmbeddingModel(settings.embedding_model_name)
    store = QdrantVectorStore(settings.qdrant_url, settings.collection_name, embeddings.vector_size)
    retriever = VacancyRetriever(embeddings, store)
    batch_size = args.batch_size or settings.indexing_batch_size
    indexed = retriever.index(chunks, recreate=not args.no_recreate, batch_size=batch_size)
    print(f"Indexed chunks: {indexed}")


if __name__ == "__main__":
    main()
