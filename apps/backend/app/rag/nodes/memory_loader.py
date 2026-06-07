"""
rag/nodes/memory_loader.py
--------------------------
Node 1: Memory Loader

Loads two things into state before any retrieval happens:
  1. chat_history  — last N raw message pairs from chat_messages table
  2. memory_summary — compressed summary of older turns from memory_summaries

Why separate these?
  Raw history gives the LLM exact phrasing for pronoun resolution.
  The summary gives context without burning tokens on old verbatim turns.
  Together they enable coherent multi-turn conversation indefinitely.
"""

from __future__ import annotations

from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.state import GraphState, ChatMessage
from app.core.database import async_session_factory

# How many recent turns to load verbatim before switching to summary
RAW_HISTORY_TURNS = 10


async def memory_loader_node(state: GraphState) -> dict:
    """
    Fetches recent chat history and latest memory summary for this session.
    Returns partial state update.
    """
    session_id = state["session_id"]

    async with async_session_factory() as db:
        history = await _load_recent_history(db, session_id)
        summary = await _load_memory_summary(db, session_id)

    return {
        "chat_history": history,
        "memory_summary": summary,
    }


async def _load_recent_history(
    db: AsyncSession,
    session_id: str,
) -> list[ChatMessage]:
    """
    Returns last RAW_HISTORY_TURNS * 2 messages (user + assistant pairs)
    in chronological order.
    """
    from app.models.session import ChatMessage as ChatMessageModel

    result = await db.execute(
        select(ChatMessageModel)
        .where(ChatMessageModel.session_id == session_id)
        .order_by(desc(ChatMessageModel.created_at))
        .limit(RAW_HISTORY_TURNS * 2)
    )
    rows = result.scalars().all()

    # Re-order chronologically (we fetched newest-first)
    return [
        ChatMessage(role=row.role, content=row.content)
        for row in reversed(rows)
    ]


async def _load_memory_summary(
    db: AsyncSession,
    session_id: str,
) -> str:
    """
    Returns the most recent compressed memory summary for this session,
    or empty string if none exists yet.
    """
    from app.models.memory import MemorySummary

    result = await db.execute(
        select(MemorySummary)
        .where(MemorySummary.session_id == session_id)
        .order_by(desc(MemorySummary.created_at))
        .limit(1)
    )
    row = result.scalar_one_or_none()
    return row.summary if row else ""