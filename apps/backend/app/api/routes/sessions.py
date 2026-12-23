"""
api/routes/sessions.py
-----------------------
GET  /sessions/{session_id}         — full session with both video metadata
GET  /sessions/{session_id}/history — paginated chat history
POST /sessions                      — create an empty session shell
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import select

from app.core.database import async_session_factory

router = APIRouter(prefix="/sessions", tags=["sessions"])


# ── Schemas ───────────────────────────────────────────────────────────────────


class SessionCreateRequest(BaseModel):
    user_id: str | None = None


class VideoMetaOut(BaseModel):
    video_label: str
    url: str
    platform: str
    status: str
    creator: str | None
    # null = not reported by the platform
    follower_count: int | None
    views: int | None
    likes: int | None
    comments: int | None
    hashtags: list[str]
    upload_date: str | None
    duration_seconds: int
    engagement_rate: float | None
    thumbnail_url: str | None


class SessionOut(BaseModel):
    session_id: str
    videos: list[VideoMetaOut]
    created_at: str


class MessageOut(BaseModel):
    role: str
    content: str
    citations: Any
    created_at: str


# ── Routes ────────────────────────────────────────────────────────────────────


@router.post("", status_code=201)
async def create_session(body: SessionCreateRequest) -> dict:
    from app.models.session import ChatSession

    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    async with async_session_factory() as db:
        db.add(
            ChatSession(
                id=session_id,
                user_id=body.user_id,
            )
        )
        await db.commit()
    return {"session_id": session_id}


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(session_id: str) -> SessionOut:
    from app.models.video import Video, VideoMetadataModel

    async with async_session_factory() as db:
        result = await db.execute(
            select(Video, VideoMetadataModel)
            .join(
                VideoMetadataModel,
                Video.id == VideoMetadataModel.video_id,
                isouter=True,
            )
            .where(Video.session_id == session_id)
        )
        rows = result.all()

    if not rows:
        raise HTTPException(status_code=404, detail="Session not found")

    videos = []
    created_at = ""
    for video, meta in rows:
        created_at = str(video.created_at)
        videos.append(
            VideoMetaOut(
                video_label=video.video_label,
                url=video.url,
                platform=video.platform,
                status=video.status,
                creator=meta.creator if meta else None,
                follower_count=meta.follower_count if meta else None,
                views=meta.views if meta else None,
                likes=meta.likes if meta else None,
                comments=meta.comments if meta else None,
                hashtags=meta.hashtags if meta else [],
                upload_date=(
                    str(meta.upload_date) if meta and meta.upload_date else None
                ),
                duration_seconds=meta.duration_seconds if meta else 0,
                engagement_rate=meta.engagement_rate if meta else None,
                thumbnail_url=meta.thumbnail_url if meta else None,
            )
        )

    return SessionOut(
        session_id=session_id,
        videos=videos,
        created_at=created_at,
    )


@router.get("/{session_id}/history")
async def get_history(
    session_id: str,
    limit: int = 50,
    offset: int = 0,
) -> list[MessageOut]:
    from app.models.session import ChatMessage

    async with async_session_factory() as db:
        result = await db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .offset(offset)
            .limit(limit)
        )
        rows = result.scalars().all()

    return [
        MessageOut(
            role=row.role,
            content=row.content,
            citations=row.citations,
            created_at=str(row.created_at),
        )
        for row in rows
    ]
