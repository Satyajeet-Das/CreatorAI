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
  - Filter Qdrant chunks that overlap that time window for both videos
  - If the query names no recognisable time, fall back to hybrid retrieval
  - Return the matching chunks as RetrievedChunk objects

Why not use semantic search for these?
  Semantic search might return the most "semantically similar" chunk,
  which may not be the one that actually covers the requested timestamp.
  A hard filter on the time window is precise and cheap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

from app.rag.state import GraphState, RetrievedChunk
from app.core.config import settings
from app.core.embeddings import collection_name

# Also fetch metadata so generator has full context
from app.rag.nodes.sql_lookup import _fetch_both_videos
from app.rag.nodes.hybrid_retriever import hybrid_retriever_node
from app.core.database import async_session_factory

MAX_CHUNKS_PER_VIDEO = 8
SCROLL_PAGE_SIZE = 256

POINT_MARGIN_SECONDS = 10.0  # context either side of "at 2:30"
INTRO_SECONDS = 15.0
OUTRO_SECONDS = 30.0


@dataclass(frozen=True)
class TimeWindow:
    """
    A time range in seconds. With from_end=True, `end` is unused and `start`
    counts back from the end of the video ("last 30 seconds").
    """

    start: float
    end: float = 0.0
    from_end: bool = False


async def timestamp_filter_node(state: GraphState) -> dict:
    """
    Fetches the chunks covering the requested time in both videos.
    Returns: { retrieved_chunks, metadata_context }
    """
    session_id = state["session_id"]

    window = _parse_time_window(state["resolved_query"])
    if window is None:
        return await hybrid_retriever_node(state)

    # Metadata first: "last N seconds" depends on the video's duration
    async with async_session_factory() as db:
        meta = await _fetch_both_videos(db, session_id)

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    chunks: list[RetrievedChunk] = []
    try:
        for label in ("A", "B"):
            duration = (meta.get(label) or {}).get("duration_seconds") or 0
            payloads = await _fetch_window(
                qdrant, session_id, label, window, float(duration)
            )
            for point_id, payload in payloads:
                chunks.append(RetrievedChunk(
                    point_id=point_id,
                    video_id=label,
                    chunk_index=int(payload.get("chunk_index", 0)),
                    start_time=float(payload.get("start_time", 0)),
                    end_time=float(payload.get("end_time", 0)),
                    text=payload.get("text", ""),
                    score=1.0,    # no ranking for exact filter
                    citation_label=_make_citation(label, payload),
                ))
    finally:
        await qdrant.close()

    return {
        "retrieved_chunks": chunks,
        "metadata_context": meta,
    }


async def _fetch_window(
    qdrant: AsyncQdrantClient,
    session_id: str,
    label: str,
    window: TimeWindow,
    duration: float,
) -> list[tuple[str, dict]]:
    """Returns (point_id, payload) for chunks overlapping the window, in time order."""
    video = [
        FieldCondition(key="session_id", match=MatchValue(value=session_id)),
        FieldCondition(key="video_id", match=MatchValue(value=label)),
    ]

    if window.from_end:
        if duration <= 0:
            every_chunk = await _scroll_all(qdrant, video)
            duration = max((float(p["end_time"]) for _, p in every_chunk), default=0.0)
        start, end = max(0.0, duration - window.start), None
    else:
        start, end = window.start, window.end

    overlap = [FieldCondition(key="end_time", range=Range(gt=start))]
    if end is not None:
        overlap.append(FieldCondition(key="start_time", range=Range(lt=end)))

    # Scroll order follows random point IDs, so sort before applying the cap
    found = await _scroll_all(qdrant, video + overlap)
    found.sort(key=lambda item: float(item[1].get("start_time", 0)))
    if window.from_end:
        return found[-MAX_CHUNKS_PER_VIDEO:]
    return found[:MAX_CHUNKS_PER_VIDEO]


async def _scroll_all(
    qdrant: AsyncQdrantClient, conditions: list[FieldCondition]
) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    offset = None
    while True:
        points, offset = await qdrant.scroll(
            collection_name=collection_name(),
            scroll_filter=Filter(must=conditions),
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        found.extend((str(p.id), p.payload or {}) for p in points)
        if offset is None:
            return found


# ── Time parsing ─────────────────────────────────────────────────────────────

_CLOCK = r"(?:\d+:)?\d{1,2}:\d{2}"
_AMOUNT = r"(\d+(?:\.\d+)?)[\s-]*(seconds?|secs?|s|minutes?|mins?|m)\b"


def _clock_seconds(text: str) -> float:
    """"2:30" → 150, "1:02:30" → 3750"""
    total = 0
    for part in text.split(":"):
        total = total * 60 + int(part)
    return float(total)


def _amount_seconds(number: str, unit: str) -> float:
    return float(number) * (60 if unit.startswith("m") else 1)


def _around(seconds: float) -> TimeWindow:
    return TimeWindow(
        max(0.0, seconds - POINT_MARGIN_SECONDS), seconds + POINT_MARGIN_SECONDS
    )


def _parse_time_window(query: str) -> TimeWindow | None:
    """
    Extracts a time window from natural language, or None if there isn't one.

      "between 1:00 and 2:00"  → 60–120
      "first 5 seconds"        → 0–5
      "last 20 seconds"        → final 20 s
      "at 2:30"                → 140–160
      "the 2-minute mark"      → 110–130
      "intro" / "hook"         → 0–15
      "outro" / "ending"       → final 30 s
    """
    q = query.lower()

    m = re.search(rf"({_CLOCK})\s*(?:-|–|—|to|and|until)\s*({_CLOCK})", q)
    if m:
        start, end = sorted((_clock_seconds(m.group(1)), _clock_seconds(m.group(2))))
        if end > start:
            return TimeWindow(start, end)

    m = re.search(rf"\b(first|opening|last|final)\s+{_AMOUNT}", q)
    if m:
        length = _amount_seconds(m.group(2), m.group(3))
        if m.group(1) in ("last", "final"):
            return TimeWindow(length, from_end=True)
        return TimeWindow(0.0, length)

    m = re.search(rf"\b{_CLOCK}\b", q)
    if m:
        return _around(_clock_seconds(m.group(0)))

    m = re.search(rf"\b(?:at|around)\s+(?:the\s+)?{_AMOUNT}", q) or re.search(
        rf"\b{_AMOUNT}\s+mark\b", q
    )
    if m:
        return _around(_amount_seconds(m.group(1), m.group(2)))

    if re.search(r"\b(outro|ending|end|conclusion)\b", q):
        return TimeWindow(OUTRO_SECONDS, from_end=True)
    if re.search(r"\b(intro|introduction|opening|hooks?|start|beginning)\b", q):
        return TimeWindow(0.0, INTRO_SECONDS)

    return None


def _make_citation(label: str, payload: dict) -> str:
    start = payload.get("start_time", 0)
    end = payload.get("end_time", 0)
    idx = payload.get("chunk_index", 0)
    mins_s = int(start) // 60
    secs_s = int(start) % 60
    mins_e = int(end) // 60
    secs_e = int(end) % 60
    return f"Video {label} | Chunk {idx} | {mins_s}:{secs_s:02d}–{mins_e}:{secs_e:02d}"