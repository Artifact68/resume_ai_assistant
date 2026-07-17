from __future__ import annotations

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the local Resume RAG Advisor prototype."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Resume RAG Advisor"
    collection_name: str = "vacancies"
    qdrant_url: str = "http://localhost:6333"
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    generator_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    chunk_size: int = Field(default=1000, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)
    min_chunk_size: int = Field(default=120, ge=1)
    default_top_k: int = Field(default=5, ge=1, le=20)
    indexing_batch_size: int = Field(default=64, ge=1, le=512)
    load_local_llm: bool = False
    debug: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
