from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.rag.embeddings import EmbeddingModel
from app.rag.qdrant_client import QdrantVectorStore
from app.services.generator import RecommendationGenerator
from app.services.retriever import VacancyRetriever

settings = get_settings()
configure_logging(settings.debug)
embeddings = EmbeddingModel(settings.embedding_model_name)
store = QdrantVectorStore(settings.qdrant_url, settings.collection_name, embeddings.vector_size)
retriever = VacancyRetriever(embeddings, store)
generator = RecommendationGenerator(settings.generator_model_name, load_model=settings.load_local_llm)
app_state = {"embeddings": embeddings, "store": store, "retriever": retriever, "generator": generator}

app = FastAPI(title=settings.app_name, version="0.1.0")
app.include_router(router)
