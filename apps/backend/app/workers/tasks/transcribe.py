"""
workers/tasks/transcribe.py
---------------------------
Celery task: full ingestion pipeline for one video.

Called by POST /ingest with:
  {
      "url": "https://youtube.com/watch?v=...",
      "session_id": "sess_abc",
      "video_label": "A"
  }

Steps:
  1. Extract transcript (caption API or Whisper)
  2. Fetch platform metadata
  3. Generate embeddings
  4. Upload to Qdrant + S3
  5. Persist to Postgres
  6. Publish progress via Redis pubsub → WebSocket → frontend
"""

from __future__ import annotations

import asyncio
from typing import Literal

from celery import Task
from sqlalchemy.ext.asyncio import AsyncSession

from app.workers.celery_app import celery_app
from app.ingestion.extracter import EmptyTranscriptError, extract_transcript
from app.ingestion.metadata import fetch_metadata
from app.ingestion.embedder import embed_chunks
from app.ingestion.uploader import upload_to_qdrant, upload_transcript_to_s3
from app.core.redis import get_redis
from app.models.video import Video, VideoMetadataModel
from app.core.config import settings

from qdrant_client import AsyncQdrantClient


VideoLabel = Literal["A", "B"]


def _publish_progress(
    session_id: str,
    video_label: str,
    step: str,
    status: str,  # "running" | "done" | "error"
    detail: str = "",
) -> None:
    """Fire-and-forget Redis pubsub message for WebSocket progress panel."""
    import redis as redis_sync
    import json

    r = redis_sync.from_url(settings.REDIS_URL)
    r.publish(
        f"ingestion:{session_id}",
        json.dumps({
            "video_label": video_label,
            "step": step,
            "status": status,
            "detail": detail,
        }),
    )


@celery_app.task(
    bind=True,
    name="tasks.ingest_video",
    max_retries=2,
    default_retry_delay=15,
    acks_late=True,         # re-queue on worker crash
)
def ingest_video(
    self: Task,
    url: str,
    session_id: str,
    video_label: VideoLabel,
) -> dict:
    """
    Synchronous Celery task wrapper around async ingestion logic.
    Celery workers are sync by default; we run the async pipeline
    in a dedicated event loop.
    """
    try:
        result = asyncio.run(
            _run_ingestion(self, url, session_id, video_label)
        )
        return result
    except EmptyTranscriptError as exc:
        # Retrying cannot help
        _publish_progress(session_id, video_label, "ingestion", "error", str(exc))
        raise
    except Exception as exc:
        _publish_progress(session_id, video_label, "ingestion", "error", str(exc))
        raise self.retry(exc=exc)


def _metadata_detail(metadata) -> str:
    views = "unknown" if metadata.views is None else f"{metadata.views:,}"
    rate = metadata.engagement_rate
    engagement = "unknown" if rate is None else f"{rate:.2f}%"
    return f"{views} views · {engagement} engagement"


async def _run_ingestion(
    task: Task,
    url: str,
    session_id: str,
    video_label: VideoLabel,
) -> dict:
    # ── Step 1: Transcript ─────────────────────────────────────────
    _publish_progress(session_id, video_label, "transcript", "running")
    extraction = extract_transcript(url)
    _publish_progress(
        session_id, video_label, "transcript", "done",
        f"{len(extraction.chunks)} chunks extracted"
    )

    # ── Step 2: Metadata ──────────────────────────────────────────
    _publish_progress(session_id, video_label, "metadata", "running")
    metadata = await fetch_metadata(
        url, extraction.platform, extraction.video_id_external
    )
    _publish_progress(session_id, video_label, "metadata", "done",
        _metadata_detail(metadata)
    )

    # ── Step 3: Embeddings ────────────────────────────────────────
    _publish_progress(session_id, video_label, "embeddings", "running")
    embed_result = await embed_chunks(extraction.chunks)
    _publish_progress(
        session_id, video_label, "embeddings", "done",
        f"{len(embed_result.embedded_chunks)} vectors generated"
    )

    # ── Step 4: Qdrant upload ─────────────────────────────────────
    _publish_progress(session_id, video_label, "vector_store", "running")
    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    point_ids = await upload_to_qdrant(
        qdrant, embed_result, metadata, session_id, video_label
    )
    await qdrant.close()
    _publish_progress(
        session_id, video_label, "vector_store", "done",
        f"{len(point_ids)} points upserted"
    )

    # ── Step 5: S3 backup ─────────────────────────────────────────
    _publish_progress(session_id, video_label, "storage", "running")
    s3_key = upload_transcript_to_s3(
        extraction.raw_text,
        [{"text": c.text, "start": c.start, "end": c.end} for c in extraction.chunks],
        session_id,
        video_label,
    )
    _publish_progress(session_id, video_label, "storage", "done", s3_key)

    # ── Step 6: Postgres ──────────────────────────────────────────
    _publish_progress(session_id, video_label, "database", "running")
    
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from sqlalchemy.pool import NullPool
    
    engine = create_async_engine(
        settings.DATABASE_URL,
        poolclass=NullPool,
        echo=False,
    )
    celery_session_factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )
    
    async with celery_session_factory() as db:
        await _persist_to_postgres(db, url, video_label, session_id, metadata)
        
    await engine.dispose()
    _publish_progress(session_id, video_label, "database", "done")

    return {
        "session_id": session_id,
        "video_label": video_label,
        "chunk_count": len(extraction.chunks),
        "engagement_rate": metadata.engagement_rate,
        "s3_key": s3_key,
    }


async def _persist_to_postgres(
    db: AsyncSession,
    url: str,
    video_label: VideoLabel,
    session_id: str,
    metadata,
) -> None:
    from datetime import date

    from app.models.video import Video, VideoMetadataModel

    upload_date = None
    if metadata.upload_date:
        upload_date = date.fromisoformat(metadata.upload_date)

    video = Video(
        session_id=session_id,
        video_label=video_label,
        url=url,
        platform=metadata.platform,
        status="ready",
    )
    db.add(video)
    await db.flush()

    meta_row = VideoMetadataModel(
        video_id=video.id,
        views=metadata.views,
        likes=metadata.likes,
        comments=metadata.comments,
        creator=metadata.creator,
        follower_count=metadata.follower_count,
        hashtags=metadata.hashtags,
        upload_date=upload_date,
        duration_seconds=metadata.duration_seconds,
        engagement_rate=metadata.engagement_rate,
        thumbnail_url=metadata.thumbnail_url,
    )
    db.add(meta_row)
    await db.commit()