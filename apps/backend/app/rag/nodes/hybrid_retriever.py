"""
rag/nodes/hybrid_retriever.py
------------------------------
Node 3c: Hybrid Retriever (synthesis intent)

Runs dense + sparse (BM25) retrieval for both videos using Qdrant's
native hybrid search, then fuses results with Reciprocal Rank Fusion (RRF).

Why hybrid over pure dense?
  Dense:  catches semantic similarity ("hook", "engagement drivers")
  Sparse: catches exact terms ("call to action", creator names, hashtags)
  RRF:    combines both rank lists without score normalisation headaches

Flow:
  1. Embed the resolved query (dense vector)
  2. Tokenise the query (sparse vector)
  3. Query Qdrant with prefetch on both vectors, fused by RRF
  4. Filter per video_id: "A" and "B" separately
  5. Return top-K chunks per video as RetrievedChunk list
"""

from __future__ import annotations

from typing import Literal

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    Prefetch,
    FusionQuery,
    Fusion,
    SparseVector,
)

from app.rag.state import GraphState, RetrievedChunk
from app.rag.nodes.sql_lookup import _fetch_both_videos
from app.core.database import async_session_factory
from app.core.config import settings
from app.core.embeddings import collection_name, embed_query
from app.core.sparse import query_sparse_vector

TOP_K_PER_VIDEO = 5  # chunks per video in context

SearchMode = Literal["hybrid", "dense", "sparse"]


async def hybrid_retriever_node(state: GraphState) -> dict:
    """
    Embeds the query, retrieves top-K chunks per video with RRF fusion.
    Returns: { retrieved_chunks, metadata_context }
    """
    session_id = state["session_id"]
    query = state["resolved_query"]

    # Embed query
    dense_vec = embed_query(query)
    sparse_vec = query_sparse_vector(query)

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    chunks: list[RetrievedChunk] = []

    for label in ("A", "B"):
        chunks.extend(
            await search_video(qdrant, session_id, label, dense_vec, sparse_vec)
        )

    await qdrant.close()

    # Load metadata for context fusion
    async with async_session_factory() as db:
        meta = await _fetch_both_videos(db, session_id)

    return {
        "retrieved_chunks": chunks,
        "metadata_context": meta,
    }


async def search_video(
    qdrant: AsyncQdrantClient,
    session_id: str,
    label: str,
    dense_vec: list[float],
    sparse_vec: dict,
    *,
    mode: SearchMode = "hybrid",
    limit: int = TOP_K_PER_VIDEO,
) -> list[RetrievedChunk]:
    """
    Best chunks for one video, highest score first. The app always uses
    "hybrid"; the single-branch modes exist so evals can compare them.
    """
    video_filter = Filter(
        must=[
            FieldCondition(key="session_id", match=MatchValue(value=session_id)),
            FieldCondition(key="video_id", match=MatchValue(value=label)),
        ]
    )

    prefetch = []
    if mode in ("hybrid", "dense"):
        prefetch.append(
            Prefetch(
                query=dense_vec, using="dense", filter=video_filter, limit=limit * 3
            )
        )
    # Skipped when the query has no word tokens
    if mode in ("hybrid", "sparse") and sparse_vec["indices"]:
        prefetch.append(
            Prefetch(
                query=SparseVector(**sparse_vec),
                using="sparse",
                filter=video_filter,
                limit=limit * 3,
            )
        )
    if not prefetch:
        return []

    results = await qdrant.query_points(
        collection_name=collection_name(),
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    chunks: list[RetrievedChunk] = []
    for point in results.points:
        payload = point.payload or {}
        start = float(payload.get("start_time", 0))
        end = float(payload.get("end_time", 0))
        idx = int(payload.get("chunk_index", 0))
        chunks.append(
            RetrievedChunk(
                point_id=str(point.id),
                video_id=label,
                chunk_index=idx,
                start_time=start,
                end_time=end,
                text=payload.get("text", ""),
                score=float(point.score or 0),
                citation_label=_make_citation(label, idx, start, end),
            )
        )
    return chunks


def _make_citation(label: str, idx: int, start: float, end: float) -> str:
    ms = int(start) // 60
    ss = int(start) % 60
    me = int(end) // 60
    se = int(end) % 60
    return f"Video {label} | Chunk {idx} | {ms}:{ss:02d}–{me}:{se:02d}"
