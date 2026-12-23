"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest
from qdrant_client import AsyncQdrantClient
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.sparse import tokenise

from app.ingestion.embedder import EmbedBatchResult, EmbeddedChunk, dense_vector_size
from app.ingestion.extracter import ExtractionResult, TranscriptChunkRaw
from app.ingestion.metadata import VideoMetadata

# Use BGE for tests unless overridden (no OpenAI key required)
os.environ.setdefault("EMBEDDING_BACKEND", "bge")
os.environ.setdefault("WHISPER_MODEL_SIZE", "tiny")
os.environ.setdefault("WHISPER_DEVICE", "cpu")
os.environ.setdefault("WHISPER_COMPUTE_TYPE", "int8")


def sample_extraction_youtube() -> ExtractionResult:
    chunks = [
        TranscriptChunkRaw(text="Never gonna give you up", start=0.0, end=5.0, chunk_index=0),
        TranscriptChunkRaw(text="Never gonna let you down", start=5.0, end=10.0, chunk_index=1),
    ]
    return ExtractionResult(
        chunks=chunks,
        platform="youtube",
        raw_text="Never gonna give you up Never gonna let you down",
        video_id_external="dQw4w9WgXcQ",
    )


def sample_metadata() -> VideoMetadata:
    return VideoMetadata(
        platform="youtube",
        external_id="dQw4w9WgXcQ",
        title="Test Video",
        creator="Rick Astley",
        follower_count=4_500_000,
        views=1_000_000,
        likes=100_000,
        comments=10_000,
        hashtags=["#music"],
        upload_date="2009-10-25",
        duration_seconds=213,
        engagement_rate=11.0,
        thumbnail_url="https://example.com/thumb.jpg",
    )


def embed_result(chunks: list[TranscriptChunkRaw]) -> EmbedBatchResult:
    dim = dense_vector_size()
    tokenised = [tokenise(c.text) for c in chunks]
    return EmbedBatchResult(
        embedded_chunks=[
            EmbeddedChunk(
                chunk=c,
                dense_vector=[0.001 * (i + 1)] * dim,
                content_hash=f"hash-{c.chunk_index}",
            )
            for i, c in enumerate(chunks)
        ],
        bm25_index=BM25Okapi(tokenised),
    )


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def db_tables():
    """Create all tables before infra tests; drop after."""
    from app.core.database import engine
    from app.models.video import Base

    await engine.dispose()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def ensure_minio_bucket():
    from app.ingestion.uploader import ensure_s3_bucket

    ensure_s3_bucket()


@pytest.fixture
async def qdrant_collection():
    """Drop and recreate Qdrant collection (e.g. after switching embedding backend)."""
    from app.ingestion.uploader import COLLECTION_NAME, ensure_collection

    client = AsyncQdrantClient(url=settings.QDRANT_URL)
    try:
        await client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    await ensure_collection(client)
    yield client
    await client.close()


@pytest.fixture
def celery_eager():
    """Run Celery tasks inline (no worker process)."""
    from app.workers.celery_app import celery_app

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_store_eager_result = True
    yield
    celery_app.conf.task_always_eager = False
    celery_app.conf.task_store_eager_result = False
