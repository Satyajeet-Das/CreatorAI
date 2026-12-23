"""Integration tests against local Docker infra (docker-compose.base.yml)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import boto3
import pytest
from sqlalchemy import select

from app.core.config import settings
from app.core.database import async_session_factory
from app.ingestion.uploader import COLLECTION_NAME, upload_to_qdrant, upload_transcript_to_s3
from app.models.memory import MemorySummary  # noqa: F401  (registers its table)
from app.models.session import ChatMessage
from app.models.video import Video, VideoMetadataModel
from app.workers.tasks import transcribe as ingest_tasks

YOUTUBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


from test.conftest import embed_result, sample_extraction_youtube, sample_metadata

@pytest.mark.infra
def test_minio_upload(ensure_minio_bucket):
    key = upload_transcript_to_s3(
        "raw transcript text",
        [{"text": "hi", "start": 0, "end": 1}],
        "sess_minio",
        "A",
    )
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT_URL,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
    )
    obj = s3.get_object(Bucket=settings.S3_BUCKET, Key=key)
    body = json.loads(obj["Body"].read())
    assert body["session_id"] == "sess_minio"
    assert body["raw_text"] == "raw transcript text"


@pytest.mark.infra
@pytest.mark.anyio
async def test_qdrant_upload(qdrant_collection):
    extraction = sample_extraction_youtube()
    metadata = sample_metadata()
    embed = embed_result(extraction.chunks)

    client = qdrant_collection
    point_ids = await upload_to_qdrant(
        client, embed, metadata, "sess_qdrant", "A"
    )
    assert len(point_ids) == 2

    collection = await client.get_collection(COLLECTION_NAME)
    assert collection.points_count >= 2


@pytest.mark.infra
@pytest.mark.anyio
async def test_postgres_persist(db_tables):
    metadata = sample_metadata()
    async with async_session_factory() as db:
        await ingest_tasks._persist_to_postgres(
            db,
            YOUTUBE_URL,
            "A",
            "sess_pg",
            metadata,
        )

    async with async_session_factory() as db:
        result = await db.execute(
            select(Video).where(Video.session_id == "sess_pg")
        )
        video = result.scalar_one()
        assert video.platform == "youtube"
        assert video.status == "ready"

        meta_result = await db.execute(
            select(VideoMetadataModel).where(VideoMetadataModel.video_id == video.id)
        )
        meta_row = meta_result.scalar_one()
        assert meta_row.views == 1_000_000
        assert meta_row.creator == "Rick Astley"


@pytest.mark.infra
@pytest.mark.anyio
async def test_messages_in_a_turn_are_ordered(db_tables):
    from app.api.routes.chat import _persist_turn
    from app.rag.nodes.memory_loader import _load_recent_history

    async with async_session_factory() as db:
        for i in range(3):
            await _persist_turn(db, "sess_order", f"q{i}", f"a{i}", [])

    async with async_session_factory() as db:
        history = await _load_recent_history(db, "sess_order")
        result = await db.execute(select(ChatMessage.created_at))
        times = result.scalars().all()

    assert [m["content"] for m in history] == ["q0", "a0", "q1", "a1", "q2", "a2"]
    assert len(set(times)) == 6


@pytest.mark.infra
@pytest.mark.anyio
async def test_full_pipeline_with_storage(db_tables, ensure_minio_bucket, qdrant_collection):
    """End-to-end pipeline: mocked extract/embed, real Postgres/Qdrant/MinIO/Redis."""
    extraction = sample_extraction_youtube()
    metadata = sample_metadata()
    embed = embed_result(extraction.chunks)

    with (
        patch.object(ingest_tasks, "extract_transcript", return_value=extraction),
        patch.object(ingest_tasks, "fetch_metadata", AsyncMock(return_value=metadata)),
        patch.object(ingest_tasks, "embed_chunks", AsyncMock(return_value=embed)),
        patch.object(ingest_tasks, "_publish_progress"),
    ):
        result = await ingest_tasks._run_ingestion(
            MagicMock(),
            YOUTUBE_URL,
            "sess_e2e",
            "B",
        )

    assert result["chunk_count"] == 2
    assert "transcripts/sess_e2e/video_B.json" in result["s3_key"]

    async with async_session_factory() as db:
        row = await db.execute(select(Video).where(Video.session_id == "sess_e2e"))
        assert row.scalar_one().video_label == "B"


@pytest.mark.integration
@pytest.mark.infra
@pytest.mark.anyio
async def test_youtube_transcript_extract_real(db_tables, ensure_minio_bucket, qdrant_collection):
    """Real YouTube captions + real storage (embeddings still mocked for speed)."""
    from app.ingestion.extracter import extract_transcript
    from app.ingestion.metadata import fetch_metadata

    extraction = extract_transcript(YOUTUBE_URL)
    assert extraction.platform == "youtube"
    assert len(extraction.chunks) > 0

    metadata = await fetch_metadata(
        YOUTUBE_URL, extraction.platform, extraction.video_id_external
    )
    assert metadata.views > 0

    embed = embed_result(extraction.chunks[:2])

    client = qdrant_collection
    ids = await upload_to_qdrant(
        client, embed, metadata, "sess_yt_real", "A"
    )
    assert len(ids) == 2


@pytest.mark.infra
@pytest.mark.slow
@pytest.mark.anyio
async def test_bge_embed_chunks():
    """Real BGE-M3 embeddings (1024-dim) — matches EMBEDDING_BACKEND=bge."""
    from app.core.config import settings
    from app.ingestion.embedder import BGE_DIMS, embed_chunks

    assert settings.EMBEDDING_BACKEND == "bge"

    chunks = sample_extraction_youtube().chunks
    result = await embed_chunks(chunks)
    assert len(result.embedded_chunks) == 2
    assert len(result.embedded_chunks[0].dense_vector) == BGE_DIMS
