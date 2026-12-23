"""Load the fixtures into local Postgres and Qdrant as eval_<pair> sessions."""

from __future__ import annotations

import json

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
from sqlalchemy import delete, select

import app.models.memory  # noqa: F401  (registers tables)
import app.models.session  # noqa: F401
from app.core.config import settings
from app.core.database import async_session_factory, engine
from app.core.embeddings import collection_name
from app.ingestion.embedder import embed_chunks
from app.ingestion.extracter import _chunk_transcript
from app.ingestion.metadata import VideoMetadata
from app.ingestion.uploader import ensure_collection, upload_to_qdrant
from app.models.video import Base, Video, VideoMetadataModel
from app.workers.tasks.transcribe import _persist_to_postgres
from evals.fetch_fixtures import FIXTURES, VIDEOS


async def seed(pairs: set[str]) -> None:
    """Replaces any earlier copy of these sessions. Other data is untouched."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    try:
        await ensure_collection(qdrant)
        for pair in sorted(pairs):
            session_id = f"eval_{pair}"
            await _delete(qdrant, session_id)
            for label, url in VIDEOS[pair].items():
                data = json.loads(
                    (FIXTURES / f"{pair}_{label}.json").read_text(encoding="utf-8")
                )
                metadata = VideoMetadata(**data["metadata"])
                embedded = await embed_chunks(_chunk_transcript(data["segments"]))
                await upload_to_qdrant(qdrant, embedded, metadata, session_id, label)
                async with async_session_factory() as db:
                    await _persist_to_postgres(db, url, label, session_id, metadata)
            print(f"seeded {session_id}", flush=True)
    finally:
        await qdrant.close()


async def _delete(qdrant: AsyncQdrantClient, session_id: str) -> None:
    await qdrant.delete(
        collection_name(),
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="session_id", match=MatchValue(value=session_id)
                    )
                ]
            )
        ),
        wait=True,
    )
    videos = select(Video.id).where(Video.session_id == session_id)
    async with async_session_factory() as db:
        await db.execute(
            delete(VideoMetadataModel).where(VideoMetadataModel.video_id.in_(videos))
        )
        await db.execute(delete(Video).where(Video.session_id == session_id))
        await db.commit()
