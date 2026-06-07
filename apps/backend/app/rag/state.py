"""
rag/state.py
------------
LangGraph state schema. Passed between every node in the graph.
Using TypedDict so LangGraph can checkpoint, serialize, and branch on it.

Design rule: nodes READ from state and return a partial dict of fields
they mutate. They never mutate state in-place.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict


# ── Intent classes emitted by the classifier node ────────────────────────────

QueryIntent = Literal["metadata", "temporal", "synthesis"]


# ── A single retrieved chunk with citation metadata ──────────────────────────

class RetrievedChunk(TypedDict):
    point_id: str           # Qdrant UUID — used for dedup
    video_id: str           # "A" | "B"
    chunk_index: int
    start_time: float
    end_time: float
    text: str
    score: float            # RRF-fused relevance score
    citation_label: str     # e.g. "Video A | Chunk 12 | 0:45–1:05"


# ── A single chat message in history ────────────────────────────────────────

class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


# ── Main graph state ──────────────────────────────────────────────────────────

class GraphState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────
    session_id: str
    query: str                          # current user message

    # ── Memory ────────────────────────────────────────────────────────────
    chat_history: list[ChatMessage]     # last N raw turns
    memory_summary: str                 # compressed summary of older turns

    # ── Classification ────────────────────────────────────────────────────
    intent: QueryIntent | None          # set by classifier node
    resolved_query: str                 # pronoun-resolved version of query

    # ── Retrieval results ─────────────────────────────────────────────────
    metadata_context: dict[str, Any]    # {A: {...}, B: {...}} from Postgres
    retrieved_chunks: list[RetrievedChunk]  # from hybrid retriever / timestamp filter

    # ── Context assembly ──────────────────────────────────────────────────
    assembled_context: str              # final prompt context block
    cited_chunks: list[RetrievedChunk]  # chunks actually referenced in context

    # ── Output ────────────────────────────────────────────────────────────
    response_tokens: list[str]          # streaming token buffer (unused in async path)
    citations: list[dict]               # structured citation objects for frontend
    error: str | None                   # set on node failure