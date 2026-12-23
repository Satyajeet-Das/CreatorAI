"""
api/routes/chat.py
------------------
POST /chat  — SSE streaming endpoint.
POST /chat/sync — Non-streaming JSON endpoint (Postman-friendly).

Flow:
  1. Validate request, build initial GraphState
  2. Run compiled LangGraph (memory → classifier → retriever → fusion)
  3. Stream generator tokens via SSE (or collect for sync response)
  4. On completion, persist message + citations to Postgres
  5. Trigger memory compression if threshold reached

SSE event types:
  data: {"type": "token",     "data": "...token..."}
  data: {"type": "citations", "data": [...]}
  data: {"type": "done",      "data": null}   (sent once the turn is saved)
  data: {"type": "error",     "data": "..."}  (stream ends; nothing is saved)
"""

from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.graph import compiled_graph
from app.rag.state import GraphState
from app.rag.nodes.generator import stream_response
from app.memory.compressor import maybe_compress
from app.core.database import async_session_factory

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)

STREAM_ERROR = "Something went wrong while generating the answer. Please try again."
SAVE_ERROR = "The answer was generated but could not be saved."


# ── Request / response schemas ────────────────────────────────────────────────


class ChatRequest(BaseModel):
    session_id: str
    query: str


class ChatResponse(BaseModel):
    session_id: str
    query: str
    response: str
    citations: list[dict]


# ── Routes ────────────────────────────────────────────────────────────────────


@router.post("", response_class=StreamingResponse)
async def chat(body: ChatRequest) -> StreamingResponse:
    """
    Runs the full RAG pipeline and streams tokens via SSE.
    Returns immediately; client reads the event stream.
    """
    return StreamingResponse(
        _generate_stream(body.session_id, body.query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


@router.post("/sync", response_model=ChatResponse)
async def chat_sync(body: ChatRequest) -> ChatResponse:
    """
    Non-streaming endpoint — returns complete response as JSON.
    Useful for Postman testing or when streaming is not available.
    """
    # ── 1. Build initial state ────────────────────────────────────────────
    initial_state: GraphState = {
        "session_id": body.session_id,
        "query": body.query,
        "chat_history": [],
        "memory_summary": "",
        "intent": None,
        "resolved_query": body.query,
        "metadata_context": {},
        "retrieved_chunks": [],
        "assembled_context": "",
        "cited_chunks": [],
        "response_tokens": [],
        "citations": [],
        "error": None,
    }

    # ── 2. Run LangGraph (memory → classifier → retriever → fusion) ───────
    try:
        final_state: GraphState = await compiled_graph.ainvoke(initial_state)
    except Exception as exc:
        return ChatResponse(
            session_id=body.session_id,
            query=body.query,
            response=f"Error: {str(exc)}",
            citations=[],
        )

    # ── 3. Stream LLM tokens and collect ──────────────────────────────────
    full_response = ""
    citations: list[dict] = []
    generation_error: str | None = None

    async for event in stream_response(final_state):
        if event["type"] == "token":
            full_response += event["data"]
        elif event["type"] == "citations":
            citations = event["data"]
        elif event["type"] == "error":
            generation_error = event["data"]
            break

    if generation_error:
        return ChatResponse(
            session_id=body.session_id,
            query=body.query,
            response=f"Error: {generation_error}",
            citations=[],
        )

    if not full_response.strip():
        return ChatResponse(
            session_id=body.session_id,
            query=body.query,
            response="No response was generated. Check backend logs and ensure the Groq model returns tokens.",
            citations=[],
        )

    # ── 4. Persist to Postgres ────────────────────────────────────────────
    async with async_session_factory() as db:
        turn_count = await _persist_turn(
            db, body.session_id, body.query, full_response, citations
        )

    # ── 5. Maybe compress memory ──────────────────────────────────────────
    await _compress_safely(body.session_id, turn_count)

    return ChatResponse(
        session_id=body.session_id,
        query=body.query,
        response=full_response,
        citations=citations,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _generate_stream(session_id: str, query: str):
    """
    Core async generator yielding SSE-formatted strings.
    """
    # ── 1. Build initial state ────────────────────────────────────────────
    initial_state: GraphState = {
        "session_id": session_id,
        "query": query,
        "chat_history": [],
        "memory_summary": "",
        "intent": None,
        "resolved_query": query,
        "metadata_context": {},
        "retrieved_chunks": [],
        "assembled_context": "",
        "cited_chunks": [],
        "response_tokens": [],
        "citations": [],
        "error": None,
    }

    # ── 2. Run LangGraph (memory → classifier → retriever → fusion) ───────
    try:
        final_state: GraphState = await compiled_graph.ainvoke(initial_state)
    except Exception:
        logger.exception("RAG graph failed for session %s", session_id)
        yield _sse({"type": "error", "data": STREAM_ERROR})
        return

    # ── 3. Stream LLM tokens ──────────────────────────────────────────────
    full_response = ""
    citations: list[dict] = []

    async for event in stream_response(final_state):
        if event["type"] == "token":
            full_response += event["data"]
            yield _sse({"type": "token", "data": event["data"]})

        elif event["type"] == "citations":
            citations = event["data"]
            yield _sse({"type": "citations", "data": citations})

        elif event["type"] == "error":
            logger.error(
                "Generation failed for session %s: %s", session_id, event["data"]
            )
            yield _sse({"type": "error", "data": STREAM_ERROR})
            return

    # ── 4. Persist to Postgres, then report completion ────────────────────
    try:
        async with async_session_factory() as db:
            turn_count = await _persist_turn(
                db, session_id, query, full_response, citations
            )
    except Exception:
        logger.exception("Could not save turn for session %s", session_id)
        yield _sse({"type": "error", "data": SAVE_ERROR})
        return

    yield _sse({"type": "done", "data": None})

    # ── 5. Maybe compress memory ──────────────────────────────────────────
    await _compress_safely(session_id, turn_count)


async def _compress_safely(session_id: str, turn_count: int) -> None:
    """The turn is already saved, so a failed summary must not fail the reply."""
    try:
        await maybe_compress(session_id, turn_count)
    except Exception:
        logger.exception("Memory compression failed for session %s", session_id)


def _sse(payload: dict) -> str:
    """Format a dict as an SSE data line."""
    return f"data: {json.dumps(payload)}\n\n"


async def _persist_turn(
    db: AsyncSession,
    session_id: str,
    user_query: str,
    assistant_response: str,
    citations: list[dict],
) -> int:
    """
    Persists both the user message and assistant response.
    Ensures session exists first to avoid foreign key violations.
    Returns the total assistant message count for this session
    (used to trigger memory compression).
    """
    from app.models.session import ChatMessage, ChatSession

    # ── Ensure session exists ─────────────────────────────────────────────
    session_exists = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id)
    )
    if not session_exists.scalar_one_or_none():
        db.add(ChatSession(id=session_id))
        await db.flush()  # Flush to ensure it's in DB before adding messages

    # clock_timestamp() rather than the now() default: now() is fixed for the
    # whole transaction, which would leave the two messages in no defined order.

    # User message
    db.add(
        ChatMessage(
            id=uuid.uuid4(),
            session_id=session_id,
            role="user",
            content=user_query,
            citations=None,
            created_at=func.clock_timestamp(),
        )
    )
    await db.flush()

    # Assistant message with citations
    db.add(
        ChatMessage(
            id=uuid.uuid4(),
            session_id=session_id,
            role="assistant",
            content=assistant_response,
            citations=citations if citations else None,
            created_at=func.clock_timestamp(),
        )
    )

    await db.commit()

    # Count total assistant turns for compression trigger
    result = await db.execute(
        select(func.count()).where(
            ChatMessage.session_id == session_id,
            ChatMessage.role == "assistant",
        )
    )
    return result.scalar_one() or 0
