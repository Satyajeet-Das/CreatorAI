"""
core/config.py
--------------
Pydantic Settings — all config from environment variables.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Postgres
    DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost:5435/videorag"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"

    # S3 / R2
    S3_ENDPOINT_URL: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET: str = "video-rag-transcripts"

    # Groq
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # YouTube Data API v3
    YOUTUBE_API_KEY: str = ""

    # Instagram Graph API
    INSTAGRAM_ACCESS_TOKEN: str = ""

    # Whisper
    WHISPER_MODEL_SIZE: str = "large-v3"
    WHISPER_DEVICE: str = "cpu"  # "cuda" for GPU workers
    WHISPER_COMPUTE_TYPE: str = "int8"  # "float16" on GPU

    # Embedding backend
    EMBEDDING_BACKEND: str = "bge"  # "bge" (local) - Groq doesn't have embeddings API


settings = Settings()
