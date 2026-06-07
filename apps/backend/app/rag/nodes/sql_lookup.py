"""
rag/nodes/sql_lookup.py
-----------------------
Node 3a: SQL Lookup (metadata intent only)

Bypasses vector search entirely for factual metadata queries.
Runs a direct Postgres query on video_metadata.

Examples routed here:
  "What's the engagement rate of each video?"
  "Who is the creator of Video B and what's their follower count?"
  "How many views does Video A have?"
  "What hashtags does Video B use?"

O(1) latency — no embedding, no Qdrant, no LLM retrieval step.
The generator node still runs, but with only structured metadata as context.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.state import GraphState
from app.core.database import async_session_factory


async def sql_lookup_node(state: GraphState) -> dict:
    """
    Fetches full metadata for both videos in this session.
    Returns: { metadata_context, retrieved_chunks: [] }
    """
    session_id = state["session_id"]

    async with async_session_factory() as db:
        meta = await _fetch_both_videos(db, session_id)

    return {
        "metadata_context": meta,
        "retrieved_chunks": [],   # no chunks needed for pure metadata queries
    }


async def _fetch_both_videos(db: AsyncSession, session_id: str) -> dict:
    from app.models.video import Video, VideoMetadataModel

    result = await db.execute(
        select(Video, VideoMetadataModel)
        .join(VideoMetadataModel, Video.id == VideoMetadataModel.video_id)
        .where(Video.session_id == session_id)
    )
    rows = result.all()

    context: dict = {}
    for video, meta in rows:
        label = video.video_label  # "A" or "B"
        context[label] = {
            "video_label": label,
            "url": video.url,
            "platform": video.platform,
            "title": "",           # populated if available
            "creator": meta.creator,
            "follower_count": meta.follower_count,
            "views": meta.views,
            "likes": meta.likes,
            "comments": meta.comments,
            "hashtags": meta.hashtags,
            "upload_date": str(meta.upload_date) if meta.upload_date else "",
            "duration_seconds": meta.duration_seconds,
            "engagement_rate": float(meta.engagement_rate),
            "thumbnail_url": meta.thumbnail_url,
        }

    return context