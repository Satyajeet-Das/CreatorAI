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

COLLECTION = "video_chunks"
TOP_K_PER_VIDEO = 5  # chunks per video in context
EMBED_DIMS = 1024  # BGE-M3 embedding dimension

_BGE_MODEL = None


def _get_bge_model():
    """Load BGE-M3 model lazily."""
    global _BGE_MODEL
    if _BGE_MODEL is None:
        from sentence_transformers import SentenceTransformer

        _BGE_MODEL = SentenceTransformer("BAAI/bge-m3")
    return _BGE_MODEL


async def hybrid_retriever_node(state: GraphState) -> dict:
    """
    Embeds the query, retrieves top-K chunks per video with RRF fusion.
    Returns: { retrieved_chunks, metadata_context }
    """
    session_id = state["session_id"]
    query = state["resolved_query"]

    # Embed query
    dense_vec = await _embed_query(query)
    sparse_vec = _tokenise_query(query)

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    chunks: list[RetrievedChunk] = []

    for label in ("A", "B"):
        video_filter = Filter(
            must=[
                FieldCondition(key="session_id", match=MatchValue(value=session_id)),
                FieldCondition(key="video_id", match=MatchValue(value=label)),
            ]
        )

        results = await qdrant.query_points(
            collection_name=COLLECTION,
            prefetch=[
                # Dense branch
                Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=video_filter,
                    limit=TOP_K_PER_VIDEO * 3,
                ),
                # Sparse branch
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec["indices"],
                        values=sparse_vec["values"],
                    ),
                    using="sparse",
                    filter=video_filter,
                    limit=TOP_K_PER_VIDEO * 3,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=TOP_K_PER_VIDEO,
            with_payload=True,
            with_vectors=False,
        )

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

    await qdrant.close()

    # Load metadata for context fusion
    async with async_session_factory() as db:
        meta = await _fetch_both_videos(db, session_id)

    return {
        "retrieved_chunks": chunks,
        "metadata_context": meta,
    }


async def _embed_query(query: str) -> list[float]:
    """Embed query using local BGE-M3 model."""
    model = _get_bge_model()
    embeddings = model.encode([query], normalize_embeddings=True)
    return embeddings[0].tolist()


def _tokenise_query(query: str) -> dict:
    """
    Build a sparse vector for the query using the same hash-based
    token mapping as the ingestion uploader.
    Each unique token gets weight 1.0 (query-time BM25 is unweighted).
    """
    tokens = query.lower().split()
    token_map: dict[int, float] = {}
    for token in tokens:
        idx = hash(token) % 30_000
        token_map[idx] = 1.0

    return {
        "indices": list(token_map.keys()),
        "values": list(token_map.values()),
    }


def _make_citation(label: str, idx: int, start: float, end: float) -> str:
    ms = int(start) // 60
    ss = int(start) % 60
    me = int(end) // 60
    se = int(end) % 60
    return f"Video {label} | Chunk {idx} | {ms}:{ss:02d}–{me}:{se:02d}"
