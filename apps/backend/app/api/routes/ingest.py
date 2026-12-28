"""
api/routes/ingest.py
--------------------
POST /ingest         — kick off ingestion for both videos
GET  /ingest/status  — WebSocket for real-time step progress
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, HttpUrl, field_validator

from app.ingestion.extracter import _detect_platform
from app.workers.tasks.transcribe import ingest_video
from app.core.redis import get_redis

router = APIRouter(prefix="/ingest", tags=["ingestion"])


class IngestRequest(BaseModel):
    url_a: HttpUrl
    url_b: HttpUrl
    session_id: str | None = None   # generated server-side if omitted

    @field_validator("url_a", "url_b")
    @classmethod
    def _supported_platform(cls, value: HttpUrl) -> HttpUrl:
        _detect_platform(str(value))  # ValueError becomes a 422
        return value


class IngestResponse(BaseModel):
    session_id: str
    task_id_a: str
    task_id_b: str
    message: str


@router.post("", response_model=IngestResponse)
async def start_ingestion(body: IngestRequest) -> IngestResponse:
    """
    Dispatches two independent Celery tasks — one per video.
    Returns session_id immediately; client subscribes to
    /ingest/status/{session_id} WebSocket for live progress.
    """
    session_id = body.session_id or f"sess_{uuid.uuid4().hex[:12]}"

    task_a = ingest_video.apply_async(
        kwargs={
            "url": str(body.url_a),
            "session_id": session_id,
            "video_label": "A",
        },
        queue="ingestion",
    )

    task_b = ingest_video.apply_async(
        kwargs={
            "url": str(body.url_b),
            "session_id": session_id,
            "video_label": "B",
        },
        queue="ingestion",
    )

    return IngestResponse(
        session_id=session_id,
        task_id_a=task_a.id,
        task_id_b=task_b.id,
        message="Ingestion started. Connect to /ingest/status/{session_id} for progress.",
    )


@router.websocket("/status/{session_id}")
async def ingestion_status_ws(websocket: WebSocket, session_id: str) -> None:
    """
    WebSocket endpoint that forwards Redis pubsub messages
    published by Celery workers as ingestion progresses.

    Message shape:
        {"video_label": "A", "step": "transcript", "status": "done", "detail": "42 chunks"}
    """
    await websocket.accept()
    redis = await get_redis()

    try:
        async with redis.pubsub() as pubsub:
            await pubsub.subscribe(f"ingestion:{session_id}")
            async for message in pubsub.listen():
                msg_type = message.get("type")
                if isinstance(msg_type, bytes):
                    msg_type = msg_type.decode("utf-8")

                if msg_type != "message":
                    continue

                data = message.get("data")
                if isinstance(data, bytes):
                    data = data.decode("utf-8")

                await websocket.send_text(data)
    except Exception:
        pass