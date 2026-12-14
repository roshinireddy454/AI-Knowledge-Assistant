from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM / embeddings provider (Google Gemini — free tier)
    google_api_key: str = ""
    llm_model: str = "gemini-3.6-flash"
    embedding_model: str = "models/gemini-embedding-001"

    # Vector store
    chroma_persist_directory: str = "./data/chroma"

    # Chunking / retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4

    # Conversation memory
    max_history_messages: int = 6

    # Agent
    max_agent_iterations: int = 4

    # Uploads
    max_upload_size_mb: int = 20
    allowed_file_types: str = "pdf,txt,docx,md"
    documents_directory: str = "./data/documents"

    # Feedback
    feedback_file: str = "./data/feedback.jsonl"

    # Rate limiting (per client IP)
    rate_limit_chat: str = "20/minute"
    rate_limit_upload: str = "10/minute"


@lru_cache
def get_settings() -> Settings:
    return Settings()
