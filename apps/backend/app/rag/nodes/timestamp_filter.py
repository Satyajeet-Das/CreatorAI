"""
rag/nodes/timestamp_filter.py
------------------------------
Node 3b: Timestamp Filter (temporal intent only)

Handles time-bounded queries using a hard Qdrant payload filter.
No dense embedding search — retrieval is exact and deterministic.

Examples routed here:
  "Compare the hooks in the first 5 seconds"
  "What happens in the intro of Video A?"
  "What does Video B say at the 2-minute mark?"

Strategy:
  - Parse the time reference from the resolved query
  - Filter Qdrant chunks where start_time <= T for both videos
  - Return the matching chunks as RetrievedChunk objects

Why not use semantic search for these?
  Semantic search might return the most "semantically similar" chunk,
  which may not be the one that actually covers the requested timestamp.
  A hard filter on start_time is precise and cheap.
"""

from __future__ import annotations

import re

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

from app.rag.state import GraphState, RetrievedChunk
from app.core.config import settings

# Also fetch metadata so generator has full context
from app.rag.nodes.sql_lookup import _fetch_both_videos
from app.core.database import async_session_factory

COLLECTION = "video_chunks"
MAX_CHUNKS_PER_VIDEO = 4


async def timestamp_filter_node(state: GraphState) -> dict:
    """
    Filters chunks by timestamp for both videos.
    Returns: { retrieved_chunks, metadata_context }
    """
    session_id = state["session_id"]
    resolved_query = state["resolved_query"]

    cutoff = _parse_time_reference(resolved_query)

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    chunks: list[RetrievedChunk] = []

    for label in ("A", "B"):
        results = await qdrant.scroll(
            collection_name=COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="session_id",
                        match=MatchValue(value=session_id),
                    ),
                    FieldCondition(
                        key="video_id",
                        match=MatchValue(value=label),
                    ),
                    FieldCondition(
                        key="start_time",
                        range=Range(lte=cutoff),
                    ),
                ]
            ),
            limit=MAX_CHUNKS_PER_VIDEO,
            with_payload=True,
            with_vectors=False,
        )
        for point, _ in zip(results[0], range(MAX_CHUNKS_PER_VIDEO)):
            payload = point.payload or {}
            start = float(payload.get("start_time", 0))
            end = float(payload.get("end_time", 0))
            chunks.append(RetrievedChunk(
                point_id=str(point.id),
                video_id=label,
                chunk_index=int(payload.get("chunk_index", 0)),
                start_time=start,
                end_time=end,
                text=payload.get("text", ""),
                score=1.0,    # no ranking for exact filter
                citation_label=_make_citation(label, payload),
            ))

    await qdrant.close()

    # Also load metadata for the generator
    async with async_session_factory() as db:
        meta = await _fetch_both_videos(db, session_id)

    return {
        "retrieved_chunks": chunks,
        "metadata_context": meta,
    }


def _parse_time_reference(query: str) -> float:
    """
    Extracts a time boundary from natural language.

    Examples:
      "first 5 seconds"  → 5.0
      "first 10 seconds" → 10.0
      "at 2:30"          → 150.0
      "intro"            → 15.0  (default for vague intro references)
      "opening"          → 15.0
    """
    query_lower = query.lower()

    # "first N seconds"
    m = re.search(r"first\s+(\d+)\s+sec", query_lower)
    if m:
        return float(m.group(1))

    # "at M:SS" or "at MM:SS"
    m = re.search(r"at\s+(\d+):(\d{2})", query_lower)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2))

    # "at Ns" (e.g. "at 30s")
    m = re.search(r"at\s+(\d+)s\b", query_lower)
    if m:
        return float(m.group(1))

    # Vague intro references
    if any(w in query_lower for w in ("intro", "opening", "hook", "start")):
        return 15.0

    # Default: first 30 seconds
    return 30.0


def _make_citation(label: str, payload: dict) -> str:
    start = payload.get("start_time", 0)
    end = payload.get("end_time", 0)
    idx = payload.get("chunk_index", 0)
    mins_s = int(start) // 60
    secs_s = int(start) % 60
    mins_e = int(end) // 60
    secs_e = int(end) % 60
    return f"Video {label} | Chunk {idx} | {mins_s}:{secs_s:02d}–{mins_e}:{secs_e:02d}"