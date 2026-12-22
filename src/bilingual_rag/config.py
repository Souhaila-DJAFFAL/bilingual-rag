"""Settings, read from environment variables that start with RAG_ or from .env."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    corpus_dir: str = "data/corpus"
    embedding_model: str = "intfloat/multilingual-e5-small"  # "hashing" = offline tests
    qdrant_url: str | None = None  # empty = in-memory
    top_k: int = 4

    llm_provider: str = "extractive"  # extractive | openai | oci
    llm_model: str = "qwen2.5:7b"
    llm_base_url: str | None = None
    llm_api_key: str = "not-needed"
    oci_endpoint: str | None = None
    oci_compartment_id: str | None = None
