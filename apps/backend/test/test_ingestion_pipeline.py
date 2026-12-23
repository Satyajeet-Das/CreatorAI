"""Unit tests for the ingestion pipeline (mocked I/O)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rank_bm25 import BM25Okapi

from app.core.embeddings import current_model
from app.ingestion.embedder import EmbedBatchResult, EmbeddedChunk
from app.ingestion.extracter import (
    EmptyTranscriptError,
    ExtractionResult,
    TranscriptChunkRaw,
)
from app.ingestion.metadata import VideoMetadata
from app.workers.tasks import transcribe as ingest_tasks


def _sample_extraction() -> ExtractionResult:
    chunks = [
        TranscriptChunkRaw(text="Hello world", start=0.0, end=2.0, chunk_index=0),
    ]
    return ExtractionResult(
        chunks=chunks,
        platform="youtube",
        raw_text="Hello world",
        video_id_external="abc12345678",
    )


def _sample_metadata() -> VideoMetadata:
    return VideoMetadata(
        platform="youtube",
        external_id="abc12345678",
        title="Test",
        creator="Creator",
        follower_count=100,
        views=1000,
        likes=50,
        comments=10,
        hashtags=["#test"],
        upload_date="2024-01-15",
        duration_seconds=120,
        engagement_rate=6.0,
        thumbnail_url="https://example.com/t.jpg",
    )


def _sample_embed_result(chunks: list[TranscriptChunkRaw]) -> EmbedBatchResult:
    tokenised = [c.text.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenised)
    dim = current_model().dims
    embedded = [
        EmbeddedChunk(
            chunk=c,
            dense_vector=[0.01] * dim,
            content_hash=f"hash-{c.chunk_index}",
        )
        for c in chunks
    ]
    return EmbedBatchResult(embedded_chunks=embedded, bm25_index=bm25)


class TestPublishProgress:
    def test_publish_progress_sends_json(self):
        mock_redis = MagicMock()
        with patch("redis.from_url", return_value=mock_redis):
            ingest_tasks._publish_progress(
                "sess_test", "A", "transcript", "done", "3 chunks"
            )
        mock_redis.publish.assert_called_once()
        channel, payload = mock_redis.publish.call_args[0]
        assert channel == "ingestion:sess_test"
        data = json.loads(payload)
        assert data["video_label"] == "A"
        assert data["step"] == "transcript"
        assert data["status"] == "done"


class TestEmptyTranscript:
    def test_reported_once_without_retry(self):
        error = EmptyTranscriptError("No speech")
        with (
            patch.object(ingest_tasks, "extract_transcript", side_effect=error),
            patch.object(ingest_tasks, "_publish_progress") as publish,
            patch.object(ingest_tasks.ingest_video, "retry") as retry,
            pytest.raises(EmptyTranscriptError),
        ):
            ingest_tasks.ingest_video.run("https://youtu.be/x", "s", "A")
        retry.assert_not_called()
        errors = [c for c in publish.call_args_list if c.args[3] == "error"]
        assert len(errors) == 1


class TestRunIngestion:
    @pytest.mark.anyio
    async def test_run_ingestion_completes_all_steps(self):
        extraction = _sample_extraction()
        metadata = _sample_metadata()
        embed_result = _sample_embed_result(extraction.chunks)

        mock_task = MagicMock()

        with (
            patch.object(ingest_tasks, "extract_transcript", return_value=extraction),
            patch.object(ingest_tasks, "fetch_metadata", AsyncMock(return_value=metadata)),
            patch.object(ingest_tasks, "embed_chunks", AsyncMock(return_value=embed_result)),
            patch.object(ingest_tasks, "upload_to_qdrant", AsyncMock(return_value=["pt-1"])),
            patch.object(ingest_tasks, "upload_transcript_to_s3", return_value="transcripts/sess/x.json"),
            patch.object(ingest_tasks, "_persist_to_postgres", AsyncMock()),
            patch.object(ingest_tasks, "_publish_progress"),
            patch.object(ingest_tasks, "AsyncQdrantClient") as mock_qdrant_cls,
        ):
            mock_qdrant = AsyncMock()
            mock_qdrant_cls.return_value = mock_qdrant

            result = await ingest_tasks._run_ingestion(
                mock_task,
                "https://www.youtube.com/watch?v=abc12345678",
                "sess_unit",
                "A",
            )

        assert result["session_id"] == "sess_unit"
        assert result["video_label"] == "A"
        assert result["chunk_count"] == 1
        assert result["engagement_rate"] == 6.0
        mock_qdrant.close.assert_awaited_once()
